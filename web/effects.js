// The particle field is painted in CSS pixels, independently of the search UI.
(() => {
  const canvas = document.querySelector("#space");
  const ctx = canvas.getContext("2d");
  const face = document.querySelector("#face");
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const tau = Math.PI * 2;
  const dust = Array.from({length: 680}, () =>
    [Math.random(), Math.random(), Math.random(), Math.random()]);
  let w, h, x = 0, y = 0, tx = 0, ty = 0, frame, last = 0, start = 0;
  function resize() {
    w = innerWidth;
    h = innerHeight;
    const ratio = Math.min(devicePixelRatio, 1.5);
    canvas.width = w * ratio;
    canvas.height = h * ratio;
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    schedule();
  }
  function schedule() {
    cancelAnimationFrame(frame);
    frame = requestAnimationFrame(draw);
  }
  addEventListener("resize", resize);
  reduced.addEventListener("change", schedule);
  new MutationObserver(() => {
    start = performance.now();
    schedule();
  }).observe(document.body, {attributes:true, attributeFilter:["data-view"]});
  addEventListener("pointermove", e => {
    if (reduced.matches || e.pointerType === "touch") return;
    tx = e.clientX / w * 2 - 1;
    ty = e.clientY / h * 2 - 1;
  });
  function draw(now) {
    const view = document.body.dataset.view;
    const busy = view === "busy";
    const reveal = view === "results" && now - start < 940;
    const moving = !reduced.matches && (busy || reveal || view === "home");
    if (moving) schedule();
    if (moving && now - last < 1000 / 65) return;
    last = now;
    const t = reduced.matches ? 0 : now * .001;
    x += ((reduced.matches ? 0 : tx) - x) * .09;
    y += ((reduced.matches ? 0 : ty) - y) * .09;
    ctx.clearRect(0, 0, w, h);
    ctx.globalCompositeOperation = "lighter";
    if (busy || (reveal && moving)) {
      const phase = Math.max(0, (now - start) / 940);
      ctx.save();
      ctx.translate(w/2,h/2);
      ctx.rotate(busy ? -t * 1.2 : phase * .3);
      for (const [a,b,c,d] of dust) {
        const r = busy ? (1 - ((b + phase * .88) % 1)) ** 2 : phase ** 1.7 * (1+c);
        const radius = r * Math.hypot(w,h) * .72 + (busy ? 74 : 0);
        const angle = tau*a + (busy ? r * 1.6 : 0);
        ctx.beginPath();
        ctx.strokeStyle = d < .45 ? "#b7ff40" : "#79ffdb";
        ctx.globalAlpha = busy ? c * (1-r) : c * (1-phase);
        ctx.lineWidth = d*1.8;
        ctx.moveTo(radius*Math.cos(angle),radius*Math.sin(angle));
        const tail = radius + r*110;
        ctx.lineTo(tail*Math.cos(angle+.022),tail*Math.sin(angle+.022));
        ctx.stroke();
      }
      ctx.restore();
      return;
    }
    if (view !== "home") return;
    face.setAttribute("transform", "translate(" + x*8 + " " + y*6 + ")");
    const orbit = document.querySelector("#orbit");
    orbit.style.transform = "translate("+ x*-14 +"px," + y*-12 + "px)";
    for (const [a,b,c,d] of dust) {
      const size = .5 + d**4*1.7;
      ctx.globalAlpha = (.39+.29*Math.sin(t*1.3+10*d)) * c;
      ctx.fillStyle = d>.7 ? "#c3ff6b" : "#d6fffc";
      ctx.fillRect((a*w+Math.sin(t*.28+b*20)*11+x*20*c+w)%w,
        (b*h-t*4*c+y*15*c+h*100)%h,size,size);
    }
    // A twisting sheet of points flows through two counter-moving light trails.
    const unit = Math.min(w / 1440, h / 850);
    const cols = Math.ceil(w / 5);
    const rows = w < 720 ? 16 : 32;
    for (let i=0; i<=cols; i++) {
      const u = i/cols;
      const edge = Math.abs(2*u-1);
      const a = u*8 + t*.42;
      const mid = h*.57 + unit*(Math.sin(a)*70 + Math.sin(u*14-t*.38)*55) + y*25;
      const spread = unit*(Math.cos(u*10 + t*.28)*95 + 27);
      const opacity = (.08 + .86*edge**1.5) * (w<720 ? .45 : 1);
      ctx.fillStyle = u<.5 ? "#98ff68" : "#69ffcc";
      for (let j=0; j<=rows; j++) {
        const f = j/rows;
        const xx = u*w + f * Math.sin(a)*18;
        const yy = mid + spread*(2*f-1) + 55*unit*Math.sin(f*4+u*9+t*.48);
        ctx.globalAlpha = opacity*(.15 + .52*(.5+.5*Math.cos(f*tau))**3);
        const size = 1.2 + .65*Math.sin(t*2+u*24+f*4);
        ctx.fillRect(xx,yy,size,size);
      }
    }
    ctx.globalAlpha=1;
  }
  resize();
})();

// Animate copies so navigation and a cancelled search never hold on to old controls.
function flyPhoto(source, target) {
  if (!source || matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  const from = source.getBoundingClientRect();
  if (!from.width) return;
  const to = target?.getBoundingClientRect();
  const photo = source.cloneNode();
  photo.alt = "";
  photo.className = "flying-photo";
  Object.assign(photo.style, {
    left: from.left + "px", top: from.top + "px",
    width: from.width + "px", height: from.height + "px",
  });
  document.body.append(photo);
  const dx = (to ? to.left + to.width/2 : innerWidth/2) - from.left - from.width/2;
  const dy = (to ? to.top + to.height/2 : innerHeight/2) - from.top - from.height/2;
  const destination = to ? `scale(${to.width/from.width},${to.height/from.height})` : "scale(.05) rotate(35deg)";
  const flight = photo.animate([
    {transform:"none",opacity:1},
    {transform:`translate(${dx}px,${dy}px) ${destination}`,opacity:to ? 1 : 0},
  ],{duration:to ? 440 : 510,easing:to ? "cubic-bezier(.2,.74,.28,1)" : "cubic-bezier(.68,0,.83,.54)"});
  flight.onfinish = flight.oncancel = () => photo.remove();
}

function revealResults() {
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  const first = document.querySelector(".ranked:not(.compact) .card");
  if (first && innerWidth > 690) {
    const box = first.getBoundingClientRect();
    const dx = (innerWidth - box.width) / 2 - box.left;
    const dy = (innerHeight - box.height) / 2 - box.top;
    const peak = Math.min(1.25, innerHeight * .79 / box.height);
    const center = `translate(${dx}px,${dy}px)`;
    first.animate([
      {transform:center+" scale(.16) rotate(-6deg)",opacity:0,filter:"brightness(2.5)",offset:0},
      {transform:center+` scale(${peak})`,opacity:1,filter:"brightness(1)",offset:.35},
      {transform:center+` scale(${peak*.98})`,offset:.6},
      {transform:"none",opacity:1,filter:"none",offset:1}
    ],{duration:1280,easing:"cubic-bezier(.22,.68,.32,1)"});
    first.closest("#library").classList.add("spotlight");
  }
  document.querySelector("#library").classList.add("reveal");
}
