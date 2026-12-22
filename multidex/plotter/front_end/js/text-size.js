import { set_attrs } from "js-utilz";

/** A singleton helper object for measuring text.  */
export class TextSizer {
    static instance = undefined;

    constructor() {
        if (this.constructor.instance !== undefined) {
            return this.constructor.instance;
        }

        // hopefully this is big enough
        if (0 && window.OffscreenCanvas != null) {
            this.canvas = new window.OffscreenCanvas(300, 150);
        } else {
            let canvas = document.createElement("canvas");
            set_attrs(canvas, {
                id: "text-sizer",
                style: "display:none",
                width: 300,
                height: 150,
            });
            document.body.appendChild(canvas);
            this.canvas = canvas;
        }
        // we're never actually going to _draw_ anything into this
        // canvas, so we don't need an alpha channel or event loop
        // synchronization
        this.ctx = this.canvas.getContext("2d", {
            alpha: false,
            desynchronized: true,
        });

        this.constructor.instance = this;
        return this;
    }

    /** Measure how big TEXT would be if it were drawn in font FONT
     *  with rendering options OPTIONS.  FONT is processed as a value
     *  for the CSS shorthand property 'font'.  All of the the text
     *  style properties for CanvasRenderingContext2D
     *  (<https://developer.mozilla.org/en-US/docs/Web/API/CanvasRenderingContext2D#text_styles>)
     *  can be set via OPTIONS (most of these correspond to additional
     *  CSS properties controlling text rendering).
     *
     *  When you actually go to draw the text, you are responsible for
     *  making sure you use the same font and style properties, or it
     *  won't come out the same size as the measurement reported.
     *  Note that this means it is unsafe to use CSS rules to style
     *  the text.  It may, however, be safe to use inheritance of
     *  SVG presentation attributes.
     */
    measure(text, font, options) {
        // we reset every text style property on every call to ensure
        // that there is no data carried over between calls; the
        // defaults here align with the documented defaults for
        // CanvasRenderingContext2D
        this.ctx.font = font;

        options ??= {};
        this.ctx.textAlign       = options.textAlign       ?? "start";
        this.ctx.textBaseline    = options.textBaseline    ?? "alphabetic";
        this.ctx.direction       = options.direction       ?? "inherit";
        this.ctx.letterSpacing   = options.letterSpacing   ?? "0px";
        this.ctx.fontKerning     = options.fontKerning     ?? "auto";
        this.ctx.fontStretch     = options.fontStretch     ?? "normal";
        this.ctx.fontVariantCaps = options.fontVariantCaps ?? "normal";
        this.ctx.textRendering   = options.textRendering   ?? "auto";
        this.ctx.wordSpacing     = options.wordSpacing     ?? "0px";
        this.ctx.lang            = options.lang            ?? "";

        if (text == null || text === "") {
            // ctx.measureText("") _should_ always produce the same
            // results as this.measure_empty but the spec does not actually
            // guarantee that
            return this.measure_empty();
        }
        if (typeof text !== "string") {
            throw new Error("cannot measure text size of a " + typeof text);
        }

        let metrics = this.ctx.measureText(text);
        return {
            // MDN: "the sum of actualBoundingBoxLeft and
            // actualBoundingBoxRight can be wider than the width of
            // the inline box (width), due to slanted/italic fonts
            // where characters overhang their advance width."
            width: metrics.actualBoundingBoxLeft +
                metrics.actualBoundingBoxRight,
            // similarly
            height: metrics.actualBoundingBoxAscent +
                metrics.actualBoundingBoxDescent,

            // we also need to know left and ascent separately so we can
            // accurately place the upper left hand corner of a <text>
            // element (the x and y attributes of <text> control the
            // position of the zero point on its baseline). supplying right
            // and descent as well may save some callers the hassle of
            // reconstructing them.
            left: metrics.actualBoundingBoxLeft,
            right: metrics.actualBoundingBoxRight,
            ascent: metrics.actualBoundingBoxAscent,
            descent: metrics.actualBoundingBoxDescent,
        };
    }

    /** Measure an absence of text; this is guaranteed to return an object
     *  with the same shape as the object returned by measure(), but all
     *  properties are set to zero.
     *
     *  Since an absence of text takes up zero space no matter what font
     *  it's drawn in, this function doesn't take any arguments.
     */
    measure_empty() {
        return {
            width:   0,
            height:  0,
            left:    0,
            right:   0,
            ascent:  0,
            descent: 0,
        };
    }
}

export default TextSizer;
