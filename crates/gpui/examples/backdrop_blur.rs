//! Backdrop filter example.
//!
//! Shows the CSS `backdrop-filter` effect: content painted behind an element is
//! blurred (and optionally desaturated or saturated) before the element's own
//! translucent background is painted on top of it.
//!
//! The three panels differ only in their backdrop filter chain:
//! 1. `backdrop_blur(24.)`
//! 2. `backdrop_blur(24.).backdrop_saturate(200.)`
//! 3. `backdrop_saturate(0.)` (grayscale, no blur)

#![cfg_attr(target_family = "wasm", no_main)]

#[path = "example_support/fonts.rs"]
mod example_support;

use gpui::{
    App, Bounds, Context, MouseButton, MouseDownEvent, MouseMoveEvent, Pixels, Point, Window,
    WindowBounds, WindowOptions, div, point, prelude::*, px, rgb, rgba, size,
};
use gpui_platform::application;

struct BackdropBlurExample {
    panels: [Point<Pixels>; 3],
    drag: Option<DragState>,
}

struct DragState {
    panel: usize,
    origin: Point<Pixels>,
    pointer: Point<Pixels>,
}

/// A vivid, gap-free background so the filter is obvious.
fn busy_background() -> impl IntoElement {
    let palette = [
        0xef4444, 0xf97316, 0xeab308, 0x22c55e, 0x06b6d4, 0x3b82f6, 0x8b5cf6, 0xec4899,
    ];
    let mut next = 0usize;
    div()
        .absolute()
        .inset_0()
        .flex()
        .flex_col()
        .children((0..9).map(|_| {
            div().flex().flex_1().children(
                (0..8)
                    .map(|_| {
                        let hex = palette[next % palette.len()];
                        next += 1;
                        div()
                            .flex_1()
                            .h_full()
                            .bg(rgb(hex))
                            .flex()
                            .items_center()
                            .justify_center()
                            .text_color(rgb(0xffffff))
                            .text_xl()
                            .child("◆")
                    })
                    .collect::<Vec<_>>(),
            )
        }))
}

impl BackdropBlurExample {
    fn panel(
        &self,
        cx: &mut Context<Self>,
        ix: usize,
        label: &'static str,
        filter: impl FnOnce(gpui::Div) -> gpui::Div,
    ) -> impl IntoElement {
        let position = self.panels[ix];
        filter(
            div()
                .absolute()
                .left(position.x)
                .top(position.y)
                .w(px(320.))
                .h(px(140.))
                .rounded_xl()
                .bg(rgba(0xffffff30))
                .border_1()
                .border_color(rgba(0xffffff80))
                .flex()
                .items_center()
                .justify_center()
                .text_color(rgb(0x111111))
                .text_xl(),
        )
        .id(("panel", ix))
        .cursor_move()
        .on_mouse_down(
            MouseButton::Left,
            cx.listener(move |this, ev: &MouseDownEvent, _, cx| {
                this.drag = Some(DragState {
                    panel: ix,
                    origin: this.panels[ix],
                    pointer: ev.position,
                });
                cx.notify();
            }),
        )
        .child(label)
    }
}

impl Render for BackdropBlurExample {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .size_full()
            .overflow_hidden()
            .child(busy_background())
            .child(self.panel(cx, 0, "backdrop_blur", |div| {
                div.backdrop_blur(px(24.))
            }))
            .child(self.panel(cx, 1, "blur + saturate(200%)", |div| {
                div.backdrop_blur(px(24.)).backdrop_saturate(200.)
            }))
            .child(self.panel(cx, 2, "saturate(0%)", |div| {
                div.backdrop_saturate(0.)
            }))
            .on_mouse_move(cx.listener(|this, ev: &MouseMoveEvent, _, cx| {
                if let Some(drag) = this.drag.as_ref() {
                    let panel = drag.panel;
                    this.panels[panel] = drag.origin + (ev.position - drag.pointer);
                    cx.notify();
                }
            }))
            .on_mouse_up(
                MouseButton::Left,
                cx.listener(|this, _, _, cx| {
                    if this.drag.take().is_some() {
                        cx.notify();
                    }
                }),
            )
    }
}

fn run_example() {
    application().run(|cx: &mut App| {
        if !example_support::load_fonts(cx) {
            return;
        }
        let bounds = Bounds::centered(None, size(px(900.0), px(640.0)), cx);
        cx.open_window(
            WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                ..Default::default()
            },
            |_window, cx| {
                cx.new(|_cx| BackdropBlurExample {
                    panels: [
                        point(px(60.), px(80.)),
                        point(px(60.), px(260.)),
                        point(px(60.), px(440.)),
                    ],
                    drag: None,
                })
            },
        )
        .detach_and_log_err(cx);
    });
}

fn main() {
    run_example();
}
