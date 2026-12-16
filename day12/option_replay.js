(() => {
  "use strict";
  if (typeof mazeBlueprints === "undefined" || !mazeBlueprints.full) return;
  const replay = document.querySelector("#option-replay");
  const part = (key) => replay.querySelector(`[data-option="${key}"]`);

  // The opening stack and moves 30–32 from artifacts/full-policy.json.
  const regionOptions = [
    ["19¹⁰", "T", "West", "East"],
    ["19⁹", "R", "West", "South"],
    ["19⁸", "F", "West", "North"],
    ["19⁷", "F", "West", "North"],
    ["19⁶", "F", "West", "North"],
    ["19⁵", "F", "West", "North"],
    ["19⁴", "F", "West", "North"],
    ["19³", "F", "West", "North"],
    ["19²", "F", "West", "North"],
  ];
  const floorEntry = { F: "West", S: "South" };
  const openingCell = [9, 0];
  const doors = { North: [0, 9], East: [9, 18], South: [18, 9], West: [9, 0] };
  const doorArrows = { North: "↑", East: "→", South: "↓", West: "←" };
  // Consecutive positions for moves 1–61, with floor S above floor F.
  const positions = [[28,0],[28,1],[29,1],[30,1],[30,2],[30,3],[30,4],[30,5],[30,6],[30,7],[30,8],[30,9],[29,9],[28,9],[27,9],[26,9],[26,10],[26,11],[25,11],[24,11],[24,10],[24,9],[24,8],[24,7],[23,7],[22,7],[21,7],[20,7],[20,8],[20,9],[19,9],[18,9],[17,9],[17,8],[17,7],[16,7],[15,7],[14,7],[13,7],[12,7],[11,7],[11,6],[11,5],[10,5],[9,5],[9,6],[9,7],[9,8],[9,9],[8,9],[7,9],[7,10],[7,11],[7,12],[7,13],[7,14],[7,15],[7,16],[7,17],[8,17],[9,17],[9,18]];
  const firstFloor = ["19", "F", "West", "North"];
  // The saved duration of the child option selected at each opening zoom.
  const openingDurations = [23994715559506, 738185414816, 24201979122, 793488014,
    26013624, 853498, 28188, 954, 30];
  const openingCalls = regionOptions.map(([, room], depth) => {
    const [width, child, , goal] = regionOptions[depth + 1] ?? firstFloor;
    return {
      tab: `Call ${width} ${child}`, kind: "Call", move: "Before move 1",
      regionCount: depth + 1, controlDepth: depth, action: `Call ${width} ${child}`,
      note: `Child crossing · ${openingDurations[depth].toLocaleString("en-US")} moves`,
      selectedChild: true, selectedGoal: goal,
    };
  });
  const frames = [
    { tab: "Start at T", kind: "Start", move: "Before move 1", regionCount: 1, controlDepth: 0,
      action: "Start in T", selectedGoal: "East" },
    ...openingCalls,
    { tab: "Traverse floor F", kind: "Floor option", level: "floor", floor: "F", goal: "North",
      action: "Cross floor F", walk: [0, 30] },
    { tab: "Return control", kind: "Return", move: "After move 30", level: "parent", floor: "F", goal: "North",
      action: "Return to the parent", note: "F reached North. Zero moves.", position: 30 },
    { tab: "Cross boundary", kind: "Boundary step", level: "parent",
      action: "Step north into S", walk: [30, 31] },
    { tab: "Call floor S", kind: "Call", move: "After move 31", level: "parent", floor: "S", goal: "East",
      action: "Call floor S", selectedGoal: "East", position: 31 },
    { tab: "Traverse floor S", kind: "Floor option", level: "floor", floor: "S", goal: "East",
      action: "Cross floor S", walk: [31, 61] },
    { tab: "Return again", kind: "Return", move: "After move 61", level: "parent", floor: "S", goal: "East",
      action: "Return to the parent", note: "S reached East. Zero moves.", position: 61 },
  ];
  const motion = matchMedia("(prefers-reduced-motion: reduce)");
  let index = 0;
  let playing = !motion.matches;
  let visible = false;
  let timer;
  let move = 0;
  let startWalking = true;
  const callDelay = 1700;
  const eventDelay = 3300;
  const controls = part("timeline");
  const tabs = frames.map((frame, i) => {
    const button = document.createElement("button");
    button.type = "button";
    const number = document.createElement("span");
    number.className = "or-step-number";
    number.textContent = i + 1;
    button.append(number, frame.tab);
    button.addEventListener("click", () => seek(i));
    const item = document.createElement("li");
    item.append(button);
    controls.append(item);
    return button;
  });

  const board = part("map");
  const tiles = [];
  for (const name of ["S", "F"]) {
    for (const row of mazeBlueprints.full.rooms[name].floor) {
      for (const tile of row) {
        const cell = document.createElement("span");
        cell.className = tile === "#" ? "or-wall" : "or-tile";
        tiles.push(cell);
        board.append(cell);
      }
    }
  }
  const marker = document.createElement("i");
  marker.setAttribute("aria-hidden", "true");
  board.append(marker);
  const tileAt = ([r, c]) => tiles[r * 19 + c];
  let lastMove = null;
  let highlightedGoal;

  function drawMap(frame) {
    const floor = frame.floor ?? "F";
    const door = tileAt(positions[floor === "F" ? 30 : 61]);
    highlightedGoal?.classList.remove("or-door");
    door.classList.add("or-door");
    highlightedGoal = door;

    if (lastMove === null || move !== lastMove + 1) {
      marker.classList.add("or-seek");
      tiles.forEach(tile => tile.classList.remove("or-track"));
      for (const visited of positions.slice(0, move + 1)) tileAt(visited).classList.add("or-track");
    } else {
      tileAt(positions[move]).classList.add("or-track");
    }
    marker.style.setProperty("--r", positions[move][0]);
    marker.style.setProperty("--c", positions[move][1]);
    // Commit manual seeks without sliding across the map.
    if (marker.classList.contains("or-seek")) marker.getBoundingClientRect();
    marker.classList.remove("or-seek");
    lastMove = move;
    if (frame.walk) part("move").textContent = `Move ${move} / ${frame.walk[1]}`;
  }

  function drawBlueprint(frame) {
    const [width, room, , regionGoal] = regionOptions[frame.controlDepth];
    const [goalRow, goalCol] = doors[regionGoal];
    const [childRow, childCol] = openingCell;
    const blueprint = mazeBlueprints.full.rooms[room].blueprint;
    const child = blueprint[childRow][childCol];
    const [childWidth] = regionOptions[frame.controlDepth + 1] ?? firstFloor;
    const cells = part("blueprint");

    part("blueprint-title").textContent = `Blueprint ${room} · zoom ${frame.controlDepth} · ${width} tiles wide`;
    part("region-exit").textContent = `Region goal ${regionGoal} · (${goalRow}, ${goalCol})`;
    part("blueprint-choice").textContent = frame.selectedChild
      ? `Child ${child} at (${childRow}, ${childCol}) · choose ${frame.selectedGoal}`
      : `Current child (${childRow}, ${childCol})`;
    const context = part("blueprint-scale");
    context.textContent = child === room && frame.selectedChild
      ? `${room} contains ${child} at (${childRow}, ${childCol}). This child is ${childWidth} tiles wide.`
      : `Each cell represents a child ${childWidth} tiles wide.`;
    cells.setAttribute("aria-label", `Blueprint ${room} at width ${width}. ${part("region-exit").textContent}. ${part("blueprint-choice").textContent}.`);
    const items = [];
    for (const [row, line] of blueprint.entries()) {
      for (const [col, roomType] of [...line].entries()) {
        const cell = document.createElement("span");
        cell.textContent = roomType;
        if (row === goalRow && col === goalCol) cell.classList.add("or-blueprint-exit");
        if (row === childRow && col === childCol) {
          cell.classList.add("or-blueprint-child");
          if (frame.selectedChild) {
            cell.dataset.direction = frame.selectedGoal.toLowerCase();
            cell.dataset.arrow = doorArrows[frame.selectedGoal];
          }
        }
        items.push(cell);
      }
    }
    cells.replaceChildren(...items);
  }

  function drawStack(frame) {
    const stack = part("stack");
    const oldCount = stack.querySelectorAll(".or-level").length;
    const floorActive = frame.level === "floor";
    const regionCount = frame.regionCount ?? regionOptions.length;
    const controlDepth = frame.controlDepth ?? regionOptions.length - 1;
    const rows = regionOptions.slice(0, regionCount).map(([width, room, entry, goal], depth) => ({
      width, room, entry, goal,
      status: !floorActive && depth === controlDepth ? "In control" : "Waiting",
    }));
    if (frame.regionCount === undefined) rows.push({
      width: "19", room: frame.floor, entry: floorEntry[frame.floor], goal: frame.goal,
      status: floorActive ? "In control"
        : frame.kind === "Return" ? "Returned"
        : frame.kind === "Call" ? "Called" : "Between options",
    });
    stack.replaceChildren();
    for (const [depth, row] of rows.entries()) {
      const layer = document.createElement("li");
      layer.className = "or-level";
      if (depth === oldCount && depth === rows.length - 1) layer.classList.add("or-push");
      layer.dataset.status = row.status.toLowerCase().replaceAll(" ", "-");
      if (row.status === "In control") layer.setAttribute("aria-current", "step");

      const scale = document.createElement("span");
      scale.className = "or-scale";
      scale.textContent = row.width;
      const route = document.createElement("span");
      route.className = "or-route";
      const room = document.createElement("strong");
      room.textContent = row.room ?? "Floor";
      const entry = document.createElement("span");
      entry.textContent = row.entry ? `From ${row.entry}` : "";
      const goal = document.createElement("span");
      goal.className = "or-goal";
      goal.textContent = row.goal ? `Goal ${row.goal}` : "";
      const status = document.createElement("small");
      status.textContent = row.status;
      route.append(room, entry);
      const goalLink = document.createElement("span");
      goalLink.className = "or-goal-link";
      goalLink.append(goal);
      layer.append(scale, route, status, goalLink);

      if (frame.regionCount === undefined && depth === rows.length - 1) {
        const handoff = document.createElement("li");
        handoff.className = "or-handoff";
        handoff.textContent = frame.kind === "Return" ? "↑ Floor returns to its parent"
          : frame.kind === "Call" ? "↓ Parent calls the floor option"
          : frame.kind === "Boundary step" ? "Parent crosses the boundary"
          : "↓ Floor takes the next move";
        stack.append(handoff);
      }
      stack.append(layer);
    }
  }

  function render() {
    const frame = frames[index];
    tabs.forEach((tab, i) => tab.setAttribute("aria-pressed", String(i === index)));
    const timeline = controls.getBoundingClientRect();
    const activeTab = tabs[index].getBoundingClientRect();
    if (activeTab.right > timeline.right) controls.scrollLeft += activeTab.right - timeline.right;
    if (activeTab.left < timeline.left) controls.scrollLeft -= timeline.left - activeTab.left;
    drawStack(frame);
    part("kind").textContent = frame.kind;
    part("move").textContent = /^[0-9]/.test(frame.move) ? `Move ${frame.move}` : frame.move;
    part("action").textContent = frame.action;
    part("note").textContent = frame.note ?? "";
    part("note").hidden = !frame.note;
    const activeGoal = frame.selectedGoal ?? (frame.level === "floor"
      ? frame.goal : regionOptions[frame.controlDepth ?? regionOptions.length - 1][3]);
    const goalDisplay = part("focus-goal");
    goalDisplay.dataset.label = frame.selectedChild || frame.kind === "Call" ? "Selected goal"
      : frame.level === "parent" ? "Parent goal" : "Goal";
    goalDisplay.textContent = activeGoal;
    part("toggle").textContent = playing ? "Pause" : "Play loop";
    part("caption").setAttribute("aria-live", playing ? "off" : "polite");
    const showBlueprint = frame.regionCount !== undefined;
    part("blueprint-view").hidden = !showBlueprint;
    part("floor-view").hidden = showBlueprint;
    if (showBlueprint) drawBlueprint(frame);
    else drawMap(frame);
  }

  function loadFrame(next) {
    index = (next + frames.length) % frames.length;
    const frame = frames[index];
    move = frame.walk?.[0] ?? frame.position ?? 0;
    startWalking = true;
    render();
  }

  function schedule() {
    clearTimeout(timer);
    if (!playing || !visible || document.hidden) return;
    const frame = frames[index];
    if (frame.walk && move < frame.walk[1]) {
      timer = setTimeout(() => {
        startWalking = false;
        move++;
        drawMap(frame);
        schedule();
      }, startWalking ? 700 : 155);
    } else {
      const delay = frame.walk ? 1100 : frame.selectedChild && frame.controlDepth > 0 ? callDelay : eventDelay;
      timer = setTimeout(() => {
        loadFrame(index + 1);
        schedule();
      }, delay);
    }
  }

  function updateVisibility() {
    const bounds = replay.getBoundingClientRect();
    const inView = bounds.top < innerHeight && bounds.bottom > 0;
    if (inView !== visible) {
      visible = inView;
      schedule();
    }
  }

  function seek(next) {
    playing = false;
    loadFrame(next);
    schedule();
  }

  part("toggle").addEventListener("click", () => {
    playing = !playing;
    render();
    updateVisibility();
    schedule();
  });
  part("previous").addEventListener("click", () => seek(index - 1));
  part("next").addEventListener("click", () => seek(index + 1));
  part("start").addEventListener("click", () => seek(0));
  part("handoff").addEventListener("click", () => seek(frames.findIndex(frame => frame.kind === "Return")));
  document.addEventListener("visibilitychange", schedule);
  window.addEventListener("scroll", updateVisibility, { passive: true });
  window.addEventListener("resize", updateVisibility);
  replay.hidden = false;
  render();
  updateVisibility();
})();
