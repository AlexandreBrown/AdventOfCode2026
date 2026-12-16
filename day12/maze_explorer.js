(() => {
  "use strict";
  const explorer = document.querySelector("#maze-explorer");
  const find = (name) => explorer.querySelector(`[data-maze="${name}"]`);
  const select = find("input");
  const current = find("current");
  const preview = find("preview");
  const breadcrumbs = find("breadcrumbs");
  const stack = find("stack");
  const motion = matchMedia("(prefers-reduced-motion: reduce)");
  const demo = {
    size: 5,
    levels: 8,
    rooms: {
      T: { blueprint: ["ABBXX", "XJTDX", "AUBKA", "XXBXX", "XXBXX"],
           floor: ["##.##", "##.##", ".....", "##.##", "##.##"] },
      A: { blueprint: ["XXXXX", "XXXXX", "AAAAA", "XXXXX", "XXXXX"],
           floor: ["##.##", "#####", ".....", "#####", "##.##"] },
      B: { blueprint: ["XXBXX", "XXBXX", "XXBXX", "XXBXX", "XXBXX"],
           floor: ["##.##", "##.##", ".#.#.", "##.##", "##.##"] },
      X: { blueprint: ["XXXXX", "XXXXX", "XXXXX", "XXXXX", "XXXXX"],
           floor: ["##.##", "#####", ".###.", "#####", "##.##"] },
      U: { blueprint: ["XXBXX", "XXBXX", "AAUXX", "XXXXX", "XXXXX"],
           floor: ["##.##", "##.##", "...#.", "#####", "##.##"] },
      J: { blueprint: ["XXXXX", "XXXXX", "XXJAA", "XXBXX", "XXBXX"],
           floor: ["##.##", "#####", ".#...", "##.##", "##.##"] },
      D: { blueprint: ["XXXXX", "XXXXX", "AADXX", "XXBXX", "XXBXX"],
           floor: ["##.##", "#####", "...#.", "##.##", "##.##"] },
      K: { blueprint: ["XXBXX", "XXBXX", "XXKAA", "XXXXX", "XXXXX"],
           floor: ["##.##", "##.##", ".#...", "#####", "##.##"] },
    }
  };
  const mazes = { demo, ...(typeof mazeBlueprints === "undefined" ? {} : mazeBlueprints) };
  const names = { demo: "5⁸ × 5⁸ demo", sample: "125 × 125 sample", full: "19¹⁰ × 19¹⁰ puzzle" };
  for (const key of Object.keys(mazes)) {
    select.add(new Option(names[key], key));
  }
  let path = [];
  let picked = null;

  function roomAt(data, pairs) {
    return pairs.reduce((name, [row, col]) => data.rooms[name].blueprint[row][col], "T");
  }

  function renderGrid(node, grid, floor, selected, choose) {
    node.style.setProperty("--side", grid.length);
    node.replaceChildren();
    for (let row = 0; row < grid.length; row++) {
      for (let col = 0; col < grid.length; col++) {
        const cell = document.createElement("button");
        const tile = grid[row][col];
        const name = floor ? (tile === "#" ? "wall" : "open tile") : `room ${tile}`;
        cell.type = "button";
        cell.className = floor ? (tile === "#" ? "maze-wall" : "maze-open") : "maze-child";
        cell.textContent = floor ? "" : tile;
        cell.setAttribute("aria-label", `${name}, row ${row}, column ${col}`);
        const active = selected?.[0] === row && selected[1] === col;
        cell.setAttribute("aria-pressed", String(active));
        cell.tabIndex = (active || (!selected && row === 0 && col === 0)) ? 0 : -1;
        cell.addEventListener("click", (event) => choose([row, col], event));
        cell.addEventListener("keydown", (event) => {
          const move = { ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] }[event.key];
          if (!move) return;
          event.preventDefault();
          const nextRow = Math.max(0, Math.min(grid.length - 1, row + move[0]));
          const nextCol = Math.max(0, Math.min(grid.length - 1, col + move[1]));
          const next = node.children[nextRow * grid.length + nextCol];
          node.querySelector('[tabindex="0"]').tabIndex = -1;
          next.tabIndex = 0;
          next.focus();
        });
        node.append(cell);
      }
    }
  }

  function jump(depth) {
    picked = path[depth] ?? null;
    path = path.slice(0, depth);
    render();
    current.querySelector('[tabindex="0"]')?.focus();
  }

  function openChild(nextPick = null) {
    path.push(picked);
    picked = nextPick;
    render();
    current.querySelector('[tabindex="0"]')?.focus();
  }

  function layerCard(data, depth, pair) {
    const name = roomAt(data, path.slice(0, depth));
    const isFloor = depth === data.levels - 1;
    const grid = data.rooms[name][isFloor ? "floor" : "blueprint"];
    const [row, col] = pair ?? [0, 0];
    const top = Math.max(0, Math.min(data.size - 5, row - 2));
    const left = Math.max(0, Math.min(data.size - 5, col - 2));
    const sheet = document.createElement("span");
    sheet.className = "maze-layer-sheet";
    sheet.setAttribute("aria-hidden", "true");
    for (let r = top; r < top + 5; r++) {
      for (let c = left; c < left + 5; c++) {
        const cell = document.createElement("i");
        const tile = grid[r][c];
        if (tile === "#") cell.className = "maze-layer-wall";
        else if (!isFloor) cell.style.setProperty("--tile-color", `hsl(${tile.charCodeAt(0) * 17 % 360} 35% 78%)`);
        if (pair && r === row && c === col) cell.classList.add("maze-layer-pick");
        sheet.append(cell);
      }
    }
    const label = document.createElement("span");
    label.textContent = `${name} ${isFloor ? "floor" : "blueprint"}`;
    const note = document.createElement("small");
    note.textContent = pair ? `(${pair.join(", ")})` : `Level ${depth + 1}`;
    label.append(note);

    const button = document.createElement("button");
    button.type = "button";
    button.className = "maze-layer-card";
    if (depth === path.length) button.setAttribute("aria-current", "step");
    button.setAttribute("aria-label", `${label.firstChild.textContent}, level ${depth + 1}`);
    button.addEventListener("click", () => jump(depth));
    button.append(sheet, label);
    return button;
  }

  function renderStack(data, pairs) {
    const layers = [...stack.querySelectorAll("li:not(.is-leaving)")];
    for (let depth = 0; depth <= path.length; depth++) {
      let layer = layers[depth];
      if (!layer) {
        layer = document.createElement("li");
        layer.className = "maze-layer";
        stack.append(layer);
      }
      layer.replaceChildren(layerCard(data, depth, pairs[depth]));
    }
    for (const layer of layers.slice(path.length + 1)) {
      if (motion.matches) {
        layer.remove();
      } else {
        layer.classList.add("is-leaving");
        layer.inert = true;
        const removeLayer = (event) => {
          if (event.animationName === "layer-leave") layer.remove();
        };
        layer.addEventListener("animationend", removeLayer);
        layer.addEventListener("animationcancel", removeLayer);
      }
    }
  }

  function cueNextClick(showChild, floor, complete, wall) {
    const leftPanel = find("left-panel");
    const rightPanel = find("right-panel");
    leftPanel.classList.toggle("maze-next", !showChild && (!complete || wall));
    rightPanel.classList.toggle("maze-next", Boolean(showChild));
    find("hint").textContent = showChild ? "Next, click the highlighted preview to zoom in."
      : !floor ? "Click a cell in the highlighted blueprint."
      : !complete || wall ? "Select an open floor tile in the highlighted grid."
      : "Floor tile selected. Use the stack to go back a level.";
  }

  function render() {
    const data = mazes[select.value];
    const name = roomAt(data, path);
    const floor = path.length === data.levels - 1;
    find("current-title").textContent = `${name} ${floor ? "floor" : "blueprint"}`;
    find("level").textContent = `Level ${path.length + 1} of ${data.levels}`;
    renderGrid(current, data.rooms[name][floor ? "floor" : "blueprint"], floor, picked, (pair, event) => {
      picked = pair;
      render();
      current.querySelector('[aria-pressed="true"]').focus();
      if (!floor && event.detail > 0 && matchMedia("(max-width: 600px)").matches) {
        find("right-panel").scrollIntoView({ block: "nearest", behavior: motion.matches ? "instant" : "smooth" });
      }
    });

    breadcrumbs.replaceChildren();
    for (let depth = 0; depth <= path.length; depth++) {
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = depth === 0 ? "T blueprint" : roomAt(data, path.slice(0, depth));
      button.setAttribute("aria-label", `${button.textContent}, level ${depth + 1}`);
      if (depth === path.length) button.setAttribute("aria-current", "step");
      button.addEventListener("click", () => jump(depth));
      breadcrumbs.append(button);
    }

    const showChild = picked && !floor;
    preview.hidden = !showChild;
    find("open").hidden = !showChild;
    if (showChild) {
      const childName = roomAt(data, [...path, picked]);
      const childFloor = path.length + 2 === data.levels;
      find("preview-title").textContent = `${childName} ${childFloor ? "floor" : "blueprint"}`;
      find("preview-note").textContent = `From ${name} at (${picked.join(", ")})`;
      renderGrid(preview, data.rooms[childName][childFloor ? "floor" : "blueprint"], childFloor, null, openChild);
    } else {
      find("preview-title").textContent = floor ? "Floor tile" : "Child preview";
      const tile = picked && data.rooms[name].floor[picked[0]][picked[1]];
      find("preview-note").textContent = floor
        ? (picked ? `(${picked.join(", ")}) · ${tile === "#" ? "wall" : "open tile"}` : "Select a floor tile.")
        : "Select a blueprint cell to see its child.";
    }

    const pairs = picked ? [...path, picked] : path;
    find("tensor").textContent = `[${pairs.map((pair) => `[${pair.join(", ")}]`).join(", ")}]`;
    const complete = floor && picked;
    const wall = complete && data.rooms[name].floor[picked[0]][picked[1]] === "#";
    renderStack(data, pairs);
    cueNextClick(showChild, floor, complete, wall);
    find("tensor-label").textContent = complete && !wall ? "Stored position tensor" : "Address preview";
    find("shape").textContent = `${pairs.length} of ${data.levels} row–column pairs`;
    const area = pairs.reduce(([r, c], [dr, dc]) => [r * data.size + dr, c * data.size + dc], [0, 0]);
    find("location").textContent = complete ? `Global tile (${area.map(n => n.toLocaleString("en-US")).join(", ")})` : "";
  }

  find("open").addEventListener("click", () => openChild());
  select.addEventListener("change", () => {
    path = [];
    picked = null;
    stack.replaceChildren();
    render();
  });
  explorer.hidden = false;
  render();
})();
