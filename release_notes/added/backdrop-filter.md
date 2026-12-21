gpui: Add backdrop filters (CSS `backdrop-filter`) with `backdrop_blur`,
`backdrop_saturate` and `backdrop_filter` style helpers. Renderers blur the
content painted behind an element with a dual-Kawase pyramid in premultiplied
alpha and composite it with source-over, so frosted glass over transparent
content has no dark fringes. Saturation is adjustable as a percentage, where
`100` is unchanged and `0` is grayscale.
