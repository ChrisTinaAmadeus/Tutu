"""Offline ranking using catalogue text, signed query terms and image appearance."""
from __future__ import annotations

import re
import unicodedata
from collections import Counter

import numpy as np

from .clip import unit

# Shared names let a tag, a caption and a query use different words for the
# same thing. Every other catalogue tag is also indexed without a dictionary.
SYNONYMS = (
    "dog|dogs|puppy|puppies|狗|小狗|狗狗|犬|狗子",
    "cat|cats|kitten|猫|猫咪|小猫",
    "bicycle|bicycles|bike|bikes|自行车|脚踏车|单车",
    "cycling|cyclist|riding|rider|骑行|骑车|骑着|骑|有人骑|骑车人",
    "person|people|man|woman|human|行人|路人|骑手|人物|有人|人",
    "swim|swimming|游泳|游水|戏水|游动",
    "run|running|奔跑|奔跑着|飞奔|跑步|跑动",
    "jump|jumping|跳跃|跃起|跳起",
    "stick|sticks|树枝|木棍|木棒|棍子|树棍|枝条",
    "grass|meadow|lawn|草地|草坪|草丛|青草",
    "water|in water|水里|水中|水面|水边|水上|水",
    "lake|lakes|湖|湖泊|湖水|湖面|湖畔|湖边",
    "river|rivers|河流|河水|河",
    "ocean|sea|海洋|海水|大海",
    "coast|coastal|seaside|海岸|海边|沿海",
    "mountain|mountains|alpine|山峰|山脉|群山|山峦|山",
    "forest|woods|森林|树林|山林|林间|林地",
    "mist|fog|misty|foggy|雾|雾气|薄雾|雾中|大雾",
    "sunlight|sunshine|sunbeam|sunrays|光束|阳光|光线",
    "path|footpath|小径|小路|步道",
    "snow|snowy|白雪|积雪|雪地|雪",
    "sunset|dusk|日落|落日|夕阳|黄昏|晚霞|傍晚",
    "sunrise|dawn|日出|朝阳|黎明|清晨|晨光",
    "night|nighttime|夜晚|夜景|夜色|夜间|夜里|夜",
    "city|urban|street|streets|城市|都市|街头|市区|街道|城市街景",
    "beach|沙滩|海滩", "building|buildings|architecture|建筑|楼房|建筑物",
    "bridge|bridges|大桥|桥梁|桥", "boat|boats|小船|船只|船|小艇",
    "reflection|reflections|倒影|倒映|映照", "trail|山道|土路|山路",
    "parked|parking|停放|停靠|停在|停着", "wall|墙壁|墙边|墙面|墙",
    "two|一对|成双|双狗|两只|两条|二只|两个", "one|一只|一条|一个|单只",
    "red|红色|红", "pink|粉色|粉红色|粉红", "yellow|黄色|金黄",
    "orange|橙色|橙红色", "green|绿色|青绿|翠绿", "blue|蓝色|蓝",
    "white|白色|白", "black|黑色|黑", "brown|棕色|褐色",
    "purple|紫色|紫", "warm|warm colors|暖色|暖色调",
)

CJK_CHARS = re.compile(r"[a-z0-9]+|[\u3400-\u9fff]+")
STOP_CHARS = frozenset("的了在和着我想希望请找张把这那它改换成要再更有一只个些点里上中")
NEGATION = (r"不要(?:有|出现)?|不想(?:要|有|看到|看见)?|不希望(?:有|出现)?|"
            r"不带|不含|没有|没(?=人)|不再|去掉|移除|去除|排除|避开|除去|而非|而不要|别再|别|"
            r"无(?=[人云雾雪水])|不(?=要|在|戴|穿|出现|是|停|游|骑|叼)|\b(?:without|exclude|avoid|not|no)\b")
POLARITY = re.compile(r"(?P<negative>" + NEGATION + r")|"
                      r"(?P<positive>而是|但(?:是)?要|改成|换成|换为|换到|改为|变成|希望|想要|想看|最好|要有|保留|"
                      r"\b(?:but|instead|with)\b)")
EXCLUSION_LIST = re.compile(r"、|以及|或者|或是|和|或|\band\b|\bor\b")
REPLACEMENT = re.compile(r"(?:把|将|从)?(.+?)(?:替换成|换成|换为|换到|改成|改为|变成)(.+)")
CHUNKS = re.compile(r"[,，。.!！?？;；：:\n]+")


def normalize(text):
    return unicodedata.normalize("NFKC", text).casefold().strip()


def split_requirements(text):
    """Return positive and negative phrases, keeping a noun after a negated modifier."""
    positive, negative = [], []
    for chunk in CHUNKS.split(normalize(text)):
        replacement = REPLACEMENT.fullmatch(chunk)
        if replacement:
            old, new = replacement.groups()
            negative.append(old)
            chunk = new
        negated = False
        start = 0
        for marker in POLARITY.finditer(chunk):
            add_phrase(chunk[start:marker.start()], negated, positive, negative)
            negated = marker.lastgroup == "negative"
            start = marker.end()
        add_phrase(chunk[start:], negated, positive, negative)
    excluded = [part for clause in negative for part in EXCLUSION_LIST.split(clause) if part.strip()]
    return " ".join(positive), excluded


def add_phrase(phrase, negated, positive, negative):
    if not phrase.strip():
        return
    if negated:
        modifier, _, subject = phrase.partition("的")
        negative.append(modifier)
        if subject:
            positive.append(subject)
    else:
        positive.append(phrase)


def fragments(text):
    """Chinese character/bigram and English word fallback for unlisted concepts."""
    result = Counter()
    for word in CJK_CHARS.findall(normalize(text)):
        if word.isascii():
            result[word] += 1
            continue
        result.update(char for char in word if char not in STOP_CHARS)
        result.update(word[i:i + 2] for i in range(len(word) - 1)
                      if not (word[i] in STOP_CHARS or word[i + 1] in STOP_CHARS))
    return result


class TagVocabulary:
    def __init__(self, items):
        self.canonical = {}
        for row in items:
            for label in [row.get("category", ""), *row.get("tags", [])]:
                value = normalize(label)
                if value:
                    self.canonical[value] = value
        for group in SYNONYMS:
            main, *aliases = group.split("|")
            for alias in [main, *aliases]:
                self.canonical[alias] = main
        alternatives = []
        for alias in sorted(self.canonical, key=lambda x: (-len(x), x)):
            pattern = re.escape(alias)
            if alias[0].isascii():
                pattern = r"(?<![a-z0-9])" + pattern
            if alias[-1].isascii():
                pattern += r"(?![a-z0-9])"
            alternatives.append(pattern)
        self.matcher = re.compile("|".join(alternatives))

    def extract(self, text):
        return {self.canonical[m.group()] for m in self.matcher.finditer(normalize(text))}


class DemoSearch:
    def __init__(self, items):
        self.vocabulary = TagVocabulary(items)
        documents, concepts, anchors = [], [], []
        for row in items:
            title = row.get("title", "")
            tags = row.get("tags", [])
            # Catalogue labels such as “无人” describe an absence, not a visible person.
            description = row.get("description") or row.get("caption") or ""
            source = " ".join([title, *tags, description, row.get("category", "")])
            document = fragments(source)
            positive = set()
            for field in [title, *tags, description, row.get("category", "")]:
                present, _ = split_requirements(field)
                positive.update(self.vocabulary.extract(present))
            document.update("@" + term for term in positive)
            documents.append(document)
            concepts.append(positive)
            # The leading tag and its neighbours clarify the often abbreviated title.
            head = self.vocabulary.extract(tags[0]) if tags else set()
            heading = self.vocabulary.extract(title) & positive
            leading = self.vocabulary.extract(" ".join(tags[:3]))
            anchors.append((head & positive, (heading & leading) or heading))

        frequency = Counter(term for doc in documents for term in doc)
        self.terms = {term: i for i, term in enumerate(sorted(frequency))}
        self.idf = np.array([1 + np.log((len(items) + 1) / (frequency[term] + 1))
                             for term in self.terms], dtype=np.float32)
        self.metadata = np.stack([self.vector(doc) for doc in documents])
        self.concepts = concepts
        self.anchors = anchors
        self.columns = {key: np.array([key in row for row in concepts], dtype=np.float32)
                        for key in set().union(*concepts)}

    def vector(self, terms):
        result = np.zeros(len(self.terms), dtype=np.float32)
        for term, count in terms.items():
            index = self.terms.get(term)
            if index is not None:
                result[index] = 1 + np.log(count)
        return unit(result * self.idf)

    def coverage(self, keys):
        cols = [self.columns[k] for k in sorted(keys) if k in self.columns]
        return np.mean(cols, axis=0) if cols else np.zeros(len(self.concepts), dtype=np.float32)

    def scores(self, text, mode, position, visual):
        if position is not None and visual is not None:
            visual = .55 * (self.metadata @ self.metadata[position]) + .45 * visual
        if mode == "image":
            return visual
        positive, negative = split_requirements(text)
        wanted = self.vocabulary.extract(positive)
        exclusions = [self.vocabulary.extract(phrase) & self.columns.keys() for phrase in negative]
        exclusions = [keys for keys in exclusions if keys]
        unwanted = set().union(*exclusions)
        terms = fragments(positive)
        terms.update("@" + term for term in wanted)
        query = self.vector(terms)
        lexical = self.metadata @ query
        supported = wanted & self.columns.keys()
        linguistic = .65 * self.coverage(supported) + .35 * lexical if supported else lexical
        if mode == "text":
            if not query.any() and not (unwanted & self.columns.keys()):
                return None
            scores = linguistic
        else:
            scores = .80 * linguistic + .20 * visual
            if position is not None:
                # The first tag usually names the subject; the title may name its setting too.
                subject, detail = self.anchors[position]
                if not subject & unwanted:
                    if subject:
                        scores += .15 * self.coverage(subject)
                    if detail:
                        scores += (.05 if subject else .20) * self.coverage(detail - unwanted)
        for excluded in exclusions:
            # A compound such as “red coat” is stronger evidence when both words match.
            # Distinct exclusions (e.g. “no cars or people”) are separate penalties.
            scores -= .90 * self.coverage(excluded) ** 2
        return scores
