'use strict';

// Local score display is independent of the camera, audio and service polling.
(() => {
  const el = id => document.getElementById(id);
  const toggle = el('modeToggle'), popover = el('modePopover');
  function closeModes() { popover.hidden = true; toggle.setAttribute('aria-expanded', 'false'); }
  toggle.onclick = () => {
    popover.hidden = !popover.hidden;
    toggle.setAttribute('aria-expanded', String(!popover.hidden));
  };
  document.addEventListener('pointerdown', event => {
    if (!popover.contains(event.target) && !toggle.contains(event.target)) closeModes();
  });
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape' && !popover.hidden) {closeModes(); toggle.focus();}
  });
  el('deviceToggle').onclick = () => {closeModes(); el('deviceDialog').showModal();};
  el('deviceClose').onclick = () => el('deviceDialog').close();
  // A calibration modal must not be hidden beneath the device dialog.
  el('calibrate').addEventListener('click', () => el('deviceDialog').close(), {capture:true});
  el('calibrationDialog').addEventListener('close', () => el('deviceToggle').focus());

  const viewport = el('scoreViewport'), image = el('scoreImage'), fileInput = el('scoreFile');
  let currentURL = null, generation = 0, zoom = 1, fit = true;
  function layoutScore() {
    if (!currentURL) return;
    const available = Math.max(1, viewport.clientWidth - 24);
    const height = Math.max(1, viewport.clientHeight - 24);
    const base = Math.min(available / image.naturalWidth, height / image.naturalHeight, 1);
    const scale = base * (fit ? 1 : zoom);
    image.style.width = Math.max(1, Math.round(image.naturalWidth * scale)) + 'px';
    el('scoreZoom').textContent = Math.round((fit ? 1 : zoom) * 100) + '%';
    el('scoreZoomOut').disabled = (fit ? 1 : zoom) <= .5;
    el('scoreZoomIn').disabled = (fit ? 1 : zoom) >= 4;
  }
  function clearScore() {
    generation++;
    image.hidden = true;
    image.removeAttribute('src');
    if (currentURL) URL.revokeObjectURL(currentURL);
    currentURL = null;
    fileInput.value = '';
    el('scoreName').textContent = '乐谱';
    el('scoreName').removeAttribute('title');
    el('scoreControls').hidden = true;
    el('scoreMessage').textContent = 'PNG / JPG / WebP · 本地显示';
  }
  el('scoreImport').onclick = () => fileInput.click();
  fileInput.onchange = async () => {
    const file = fileInput.files[0];
    if (!file) return;
    const token = ++generation;
    fileInput.value = ''; // Allow re-importing the same file after an error or clear.
    if (!['image/png', 'image/jpeg', 'image/webp'].includes(file.type) || !file.size || file.size > 20 * 1024 * 1024) {
      el('scoreMessage').textContent = '请选择不超过 20 MB 的 PNG、JPG 或 WebP 图片。';
      return;
    }
    const candidateURL = URL.createObjectURL(file);
    el('scoreMessage').textContent = '正在读取乐谱…';
    try {
      const candidate = new Image();
      candidate.src = candidateURL;
      await candidate.decode();
      if (token !== generation) {URL.revokeObjectURL(candidateURL); return;}
      if (candidate.naturalWidth * candidate.naturalHeight > 24000000) throw Error('图片过大，请缩小至 2400 万像素以内。');
      const previous = currentURL;
      image.src = candidateURL;
      image.alt = '乐谱：' + file.name;
      currentURL = candidateURL;
      if (previous) URL.revokeObjectURL(previous);
      image.hidden = false;
      zoom = 1; fit = true;
      el('scoreName').textContent = file.name;
      el('scoreName').title = file.name;
      el('scoreControls').hidden = false;
      el('scoreMessage').textContent = '';
      // The visible image may finish loading after the pre-decoded image.
      image.onload = layoutScore;
      if (image.complete && image.naturalWidth) layoutScore();
      viewport.scrollTop = viewport.scrollLeft = 0;
    } catch (error) {
      URL.revokeObjectURL(candidateURL);
      if (token === generation) el('scoreMessage').textContent = error.message.startsWith('图片过大') ? error.message : '无法读取此图片，请选择有效的乐谱图片。';
    }
  };
  el('scoreClear').onclick = clearScore;
  el('scoreFit').onclick = () => {fit = true; zoom = 1; layoutScore(); viewport.scrollTop = viewport.scrollLeft = 0;};
  function changeZoom(factor) {zoom = Math.min(4, Math.max(.5, (fit ? 1 : zoom) * factor)); fit = false; layoutScore();}
  el('scoreZoomIn').onclick = () => changeZoom(1.25);
  el('scoreZoomOut').onclick = () => changeZoom(.8);
  new ResizeObserver(layoutScore).observe(viewport);
  window.addEventListener('pagehide', event => {
    // Keep object URLs alive when the page enters the browser's back/forward cache.
    if (!event.persisted) {generation++; if (currentURL) URL.revokeObjectURL(currentURL);}
  });

  // Five offset logarithmic spirals; r grows by phi every quarter-turn.
  // The opaque panels naturally mask their centers, revealing only margin arcs.
  const phi = (1 + Math.sqrt(5)) / 2, growth = Math.log(phi) / (Math.PI / 2);
  for (let line = 0; line < 5; line++) {
    const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    const points = [];
    for (let step = 0; step <= 320; step++) {
      const angle = -Math.PI + step / 320 * Math.PI * 2.25;
      const radius = 120 * Math.exp(growth * (angle + Math.PI)) + line * 7;
      points.push((step ? 'L' : 'M') + (1600 / phi + radius * Math.cos(angle)).toFixed(2) + ',' + (900 / (phi * phi) + radius * Math.sin(angle)).toFixed(2));
    }
    path.setAttribute('d', points.join(' '));
    el('staffLines').appendChild(path);
  }
})();
