"""Run against the built-in gallery with Playwright and a local Chromium browser."""
import argparse
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]


def run(url, chrome=None):
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=chrome)
        page = browser.new_page(viewport={"width": 1440, "height": 960}, reduced_motion="reduce")
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.goto(url)
        expect(page.locator(".floating")).to_have_count(6)
        expect(page.locator(".photo-button")).to_have_count(0)
        page.locator('[data-action="shuffle"]').click()
        page.locator('[data-action="example"]').first.click()
        expect(page.locator("#reference img")).to_be_visible()
        page.locator('[data-action="clear-ref"]').click()
        page.locator("#reference").click()
        page.locator('dialog [data-action="select-ref"][data-id="dog-meadow"]').click()
        first_query = "找一只在水里游泳的狗"
        page.locator("#query").fill(first_query)
        page.get_by_role("button", name="开始检索").click()
        expect(page.locator(".photo-button").first).to_have_attribute("data-id", "swimming-dog")
        page.locator(".photo-button").first.click()
        expect(page.locator("dialog .condition")).to_contain_text(first_query)
        page.locator('[data-action="detail-save"]').click()
        page.locator('[data-action="detail-compare"]').click()
        page.locator('[data-action="use-ref"]').click()
        page.locator("#query").fill("希望有两只狗一起游泳")
        page.get_by_role("button", name="开始检索").click()
        expect(page.locator(".photo-button").first).to_have_attribute("data-id", "swimming-pair")
        page.locator(".photo-button").first.click()
        page.locator('[data-action="detail-compare"]').click()
        page.locator('dialog [data-action="compare"]').click()
        expect(page.locator(".compare-card")).to_have_count(2)
        page.keyboard.press("Escape")
        page.locator('[data-page="history"]').click()
        expect(page.locator(".history-row")).to_have_count(2)
        page.locator(".history-row").filter(has=page.locator("strong", has_text=first_query)).click()
        expect(page.locator("#query")).to_have_value(first_query)
        page.locator("#query").fill("草地上奔跑的狗")
        page.get_by_role("button", name="开始检索").click()
        expect(page.locator(".active-query")).to_contain_text("草地上奔跑的狗")
        page.locator('[data-page="history"]').click()
        page.reload()
        expect(page.locator(".history-row")).to_have_count(3)
        expect(page.locator(".history-row small").filter(has_text=f"接续「{first_query}」")).to_have_count(2)
        page.locator('[data-page="favorites"]').click()
        expect(page.locator(".photo-button")).to_have_count(1)
        expect(page.locator(".photo-button")).to_have_attribute("data-id", "swimming-dog")

        page.locator('[data-page="explore"]').click()
        page.locator("#mode").select_option("image")
        page.locator("#reference").click()
        with page.expect_file_chooser() as chooser:
            page.locator('[data-action="upload"]').click()
        chooser.value.set_files(ROOT / "gallery/images/alpine-lake.jpg")
        expect(page.locator("#reference img")).to_be_visible()
        page.get_by_role("button", name="开始检索").click()
        expect(page.locator(".active-query")).to_contain_text("仅用图片")
        page.locator("#mode").select_option("text")
        page.locator("#query").fill("山峰和湖泊")
        page.get_by_role("button", name="开始检索").click()
        expect(page.locator(".active-query")).to_contain_text("仅用文字")

        phone = browser.new_page(viewport={"width": 390, "height": 844}, is_mobile=True, has_touch=True)
        phone.goto(url)
        expect(phone.locator(".examples")).to_be_visible()
        assert phone.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        phone.locator('[data-action="example"]').first.click()
        phone.locator("#query").press("Enter")
        expect(phone.locator(".photo-button").first).to_have_attribute("data-id", "swimming-dog")
        assert phone.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        phone.locator('[data-page="favorites"]').click()
        expect(phone.locator("#page-title")).to_have_text("我的收藏")
        assert not errors, errors
        browser.close()
    print("通过：三种检索、上传、详情、连续检索、历史分支、收藏与对比、刷新持久化、手机布局与导航。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument("--chrome", help="Chromium 可执行文件路径；默认使用 Playwright 安装的 Chromium。")
    args = parser.parse_args()
    run(args.url, args.chrome)
