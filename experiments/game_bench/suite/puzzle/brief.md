# Sokoban-style puzzle

Build a playable one-screen grid puzzle in one `index.html`. The player moves
on a grid and pushes boxes onto goals. The first level starts with one box
directly to the player's right and one goal. Add moves, pushes, a solved
state, and restart.

## Output

Return exactly one complete `index.html`. No markdown fences or commentary.
All CSS and JavaScript inline. No external fonts, images, libraries, modules,
or network requests. Use a 2D canvas at **960x540**. The game starts
automatically.

## Controls

Arrow keys move one grid cell. `R` restarts.

## Required test API

The page exposes this object before the first frame:

```js
window.__hive = {
  ready: true,
  reset() { /* restore the initial state */ },
  state() {
    return {
      phase: "play" | "win",
      player: { x: 2, y: 3, hp: 1, maxHp: 1 },
      boxes: [{ x: 3, y: 3 }],
      goals: [{ x: 6, y: 3 }],
      moves: 0,
      pushes: 0,
      solved: false,
      gameOver: false
    };
  }
};
```

`state()` is cheap and side-effect free. `reset()` restores the player, boxes,
goals, moves, pushes, and solved state.

## Acceptance

The harness opens the file in Chromium and checks:

- the page loads with no page errors;
- a 2D canvas exists at 960x540;
- `window.__hive.ready` is true and `state()` returns the required fields;
- the first level has one box adjacent to the player and at least one goal;
- holding `ArrowRight` moves `player.x` or pushes the adjacent box;
- pushing changes a box position and increments `pushes`;
- `reset()` restores the initial player/box layout and counters;
- the canvas animates between two frames;
- no external network request is made.
{{EXAMPLE_SECTION}}
