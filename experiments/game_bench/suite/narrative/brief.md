# Branching narrative scene

Build a playable one-screen visual-novel scene in one `index.html`. Show a
scene, at least two choices, and a branch that changes the text/state. Include
a reset and a clear end state.

## Output

Return exactly one complete `index.html`. No markdown fences or commentary.
All CSS and JavaScript inline. No external fonts, images, libraries, modules,
or network requests. Use a 2D canvas at **960x540**. The game starts
automatically.

## Controls

`1`, `2`, and `3` choose an option. `R` restarts.

## Required test API

The page exposes this object before the first frame:

```js
window.__hive = {
  ready: true,
  reset() { /* restore the initial scene */ },
  state() {
    return {
      phase: "scene" | "end",
      scene: "station",
      choices: ["Open the door", "Call for help"],
      chosen: null,
      history: [],
      gameOver: false
    };
  }
};
```

`state()` is cheap and side-effect free. `reset()` restores the first scene,
choices, chosen, history, and end state.

## Acceptance

The harness opens the file in Chromium and checks:

- the page loads with no page errors;
- a 2D canvas exists at 960x540;
- `window.__hive.ready` is true and `state()` returns the required fields;
- at least two choices are visible in the initial state;
- pressing `1` records a choice and changes `chosen`, `history`, or `scene`;
- the scene ends cleanly without page errors;
- `reset()` restores the first scene and empty history;
- the canvas animates between two frames;
- no external network request is made.
{{EXAMPLE_SECTION}}
