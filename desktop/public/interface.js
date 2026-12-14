const outlines = {
  folder: "M3 6a2 2 0 0 1 2-2h5l2 3h7a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2Z M3 10h18",
  file: "M5 3h9l5 5v13H5Z M14 3v6h5 M9 13h6 M9 17h4",
  attach: "M9 13l7-7a2.2 2.2 0 0 1 3 3L9 19a4 4 0 0 1-6-6L14 2 M7 15l9-9",
  send: "M12 20V4 M5 11l7-7 7 7",
  spark: "M10 3Q11 12 19 13Q11 14 10 22Q9 14 1 13Q9 12 10 3Z M19 2v6 M16 5h6",
  settings: "M3 7h5m4 0h9M3 17h10m4 0h4 M8 5h4v4H8z M13 15h4v4h-4z",
  play: "M6 4l13 8-13 8Z",
  arrow: "M4 12h16m-6-6 6 6-6 6",
};
function uiIcon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg","svg");
  svg.setAttribute("viewBox","0 0 24 24");
  svg.setAttribute("class","workspace-icon");
  svg.setAttribute("aria-hidden","true");
  const path = document.createElementNS(svg.namespaceURI,"path");
  path.setAttribute("d",outlines[name]);
  svg.append(path);
  return svg;
}
