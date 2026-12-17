const viewer = document.querySelector('dialog');
const pane = viewer.querySelector('.viewport');
const image = pane.querySelector('img');
const toggle = viewer.querySelector('#fit');
const original = viewer.querySelector('#open');
function scaleFigure(detail, x = 0.5, y = 0.5) {
  pane.classList.toggle('detail', detail);
  toggle.textContent = detail ? toggle.dataset.fit : toggle.dataset.expand;
  pane.scrollLeft = x * image.clientWidth - pane.clientWidth / 2;
  pane.scrollTop = y * image.clientHeight - pane.clientHeight / 2;
}
if (typeof viewer.showModal === 'function') {
  document.querySelectorAll('a.zoom').forEach(link => {
    link.addEventListener('click', event => {
      if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      const source = link.querySelector('img');
      image.alt = source.alt;
      original.href = image.src = link.href;
      image.style.setProperty('--pixels', source.getAttribute('width') + 'px');
      viewer.showModal();
      scaleFigure(false);
    });
  });
  toggle.addEventListener('click', () => scaleFigure(!pane.classList.contains('detail')));
  image.addEventListener('click', e => {
    const box = image.getBoundingClientRect();
    scaleFigure(!pane.classList.contains('detail'), (e.clientX - box.left) / box.width, (e.clientY - box.top) / box.height);
  });
  viewer.querySelector('#close').addEventListener('click', () => viewer.close());
  viewer.addEventListener('click', e => { if (e.target === viewer) viewer.close(); });
}
document.querySelectorAll('video').forEach(video => {
  video.addEventListener('play', () => {
    document.querySelectorAll('video').forEach(other => { if (other !== video) other.pause(); });
  });
});
const language = document.querySelector('.lang');
const alternate = language.href;
function keepSection() {
  language.href = alternate + (/^#(method|exp[1-3])$/.test(location.hash) ? location.hash : '');
}
window.addEventListener('hashchange', keepSection);
keepSection();
