(() => {
  const $ = id => document.getElementById(id);
  const reports = JSON.parse($('data').textContent);
  const pages = [...document.querySelectorAll('article')];
  const expand = $('expand');
  let active;
  function disclosure() {
    const all = [...active.querySelectorAll('details')].every(d => d.open);
    expand.textContent = all ? 'Collapse all' : 'Expand all';
    expand.setAttribute('aria-expanded', String(all));
  }
  function select(i) {
    for (const page of pages) {
      page.hidden = page !== pages[i];
      for (const node of page.querySelectorAll('[data-section], [data-check]')) {
        if (page.hidden) node.removeAttribute('id');
        else node.id = node.dataset.section || node.dataset.check;
      }
    }
    active = pages[i];
    for (const link of document.querySelectorAll('nav a[href^="#"]')) {
      link.hidden = !active.querySelector(link.hash);
    }
    disclosure();
    for (const key of ['summary','explain','report']) {
      const link = $(key);
      const json = key === 'report';
      const text = reports[i][key];
      if (link.href) URL.revokeObjectURL(link.href);
      link.href = URL.createObjectURL(new Blob([text+'\n'],{type:json?'application/json':'text/plain;charset=utf-8'}));
      const tier = reports[i].tier;
      link.download = 'stfu-bench-'+(tier || 'run')+'-'+(i+1)+'-'+key+(json?'.json':'.txt');
    }
  }
  function jump() {
    const node = $(location.hash.slice(1));
    if (node && active.contains(node)) {
      if (node.matches('details')) node.open = true;
      node.scrollIntoView();
    }
  }
  document.addEventListener('toggle',disclosure,true);
  expand.onclick = () => {
    const open = expand.getAttribute('aria-expanded') !== 'true';
    active.querySelectorAll('details').forEach(d => {d.open = open;});
    disclosure();
  };
  if ($('picker')) $('picker').onchange = e => {select(+e.target.value);jump();};
  select($('picker') ? +$('picker').value : 0);
  window.addEventListener('hashchange',jump);
  jump();
})();
