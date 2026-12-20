gpui: `SmoothScrollState::tick` now returns a `ScrollStep`, and the
`drive_smooth_scroll` callback receives one. Touchpad pans now carry their
velocity into a friction glide when the gesture ends. [Match on the
step](#migration) instead of treating the value as an absolute offset.

## Match on the step

The absolute offset is now `ScrollStep::To`; a glide reports `ScrollStep::By`
with a relative movement:

```rust
// Before
move |position, _, _| *offset.borrow_mut() = position;

// After
move |step, _, _| match step {
    ScrollStep::To(position) => *offset.borrow_mut() = position,
    ScrollStep::By(delta) => *offset.borrow_mut() += delta,
}
```
