import { h } from "hscrpt";
import { h_action_palette, h_selectable_palette, h_labeled_knob } from "toolbar";
import { MarkerScale, MAX_MARKERS } from "markers";
import { h_circle } from "plotter/plotpane";
import { DataSet } from "plotter/dataset";
import { set_attrs } from "js-utilz";

const MIN = Math.min;
const MAX = Math.max;
const ISNAN = Number.isNaN;

// FIXME: this is only good for MCAM and belongs in the back end anyway
const SKIP_COLUMNS = [
    "ltst", "seq_id", "name", "modification_time",
];

export class MainDataSet extends DataSet {
    //
    // core DataSet functionality
    //

    constructor(colspecs, on_select_hook, on_axis_change_hook) {
        super();

        let avail_columns = { ident: [], qual: [], quant: [] };
        let qual_unique = {};
        let columns = { x: null, y: null, shape: null, id: null };
        for (let [col, spec] of Object.entries(colspecs)) {
            // we do this because there might not *be* an "id" column
            // (although there are probably going to be problems if there
            // isn't)
            if (col === "id") {
                columns.id = col;
                continue;
            }

            if (!spec.meta || SKIP_COLUMNS.includes(col)) {
                continue;
            }

            // for now, exclude qualitative columns that we don't have
            // enough shapes for
            if (spec.type === "qual" && spec.unique.length > MAX_MARKERS) {
                continue;
            }

            avail_columns[spec.type].push(col);
            if (spec.type === "qual") {
                qual_unique[col] = spec.unique;
            }
        }
        this.avail_columns = avail_columns;
        this.qual_unique = qual_unique;

        // Use the first available quantitative meta column as the default X
        // axis and the second as the default Y axis.  But don't pick "sol"
        // as the default X or Y axis (it's fine if it gets selected later).
        for (let col of avail_columns.quant) {
            if (col === "sol") {
                continue;
            }
            if (columns.x == null) {
                columns.x = col;
                continue;
            }
            if (columns.y == null) {
                columns.y = col;
                continue;
            }
            break;
        }

        // Use the first available qualitative meta column as the default
        // marker axis.
        columns.shape = avail_columns.qual[0] ?? "";

        this.columns = columns;
        this.filtered = { x: [], y: [], shape: [], id: [] };
        this.on_select_hook =
            on_select_hook ?? ((ignore) => undefined);
        this.on_axis_change_hook =
            on_axis_change_hook ?? ((...ignore) => undefined);

        // for the marker size and opacity sliders
        this.marker_size = 20;
        this.marker_opacity = 100;
        this.plot_element = null;
        this.shaper = new MarkerScale(
            "main-shapes",
            this.qual_unique[columns.shape],
            {
                class: "obs-point",
            }
        );
    }

    clear_data() {
        super.clear_data();
        this.filtered = { x: [], y: [], shape: [], id: [] };
    }

    query_for_data(params) {
        if (params == null || typeof params !== "object") {
            throw new Error("bad params to MainDataSet.query_for_data");
        }
        if (Object.keys(params).length > 0) {
            throw new Error("not yet implemented: query for non-default data");
        }

        let query = new URLSearchParams();
        query.append("columns", Object.values(this.columns).join(","));
        return fetch(`/data?${query}`);
    }

    find_data_limits() {
        let x = this.data[this.columns.x];
        let y = this.data[this.columns.y];
        let shape = this.data[this.columns.shape];
        let id = this.data[this.columns.id];

        let f = { x: [], y: [], shape: [], id: [] };

        let xmin = Infinity;
        let ymin = Infinity;
        let xmax = -Infinity;
        let ymax = -Infinity;
        for (let i = 0; i < MAX(x.length, y.length, shape.length); i++) {
            if (x[i] == null || y[i] == null || shape[i] == null || id[i] == null
                || ISNAN(x[i]) || ISNAN(y[i])) {
                continue;
            }
            xmin = MIN(x[i], xmin);
            xmax = MAX(x[i], xmax);
            ymin = MIN(y[i], ymin);
            ymax = MAX(y[i], ymax);

            f.x.push(x[i]);
            f.y.push(y[i]);
            f.shape.push(shape[i]);
            f.id.push(id[i]);
        }

        this.filtered = f;
        return {
            x: [xmin, xmax],
            y: [ymin, ymax],
        };
    }

    augment_defs() {
        return this.shaper.symbol_defs();
    }

    represent_data() {
        let { x, y, shape, id } = this.filtered;
        if (x.length != y.length
            || x.length != shape.length
            || x.length != id.length)
            throw new Error([
                "length mismatch",
                `${this.columns.x}[${x.length}]`,
                `${this.columns.y}[${y.length}]`,
                `${this.columns.shape}[${shape.length}]`,
                `${this.columns.id}[${id.length}]`,
            ].join(", "));

        let points = [];
        for (let i = 0; i < x.length; i++) {
            points.push(this.shaper.marker(
                shape[i],
                {
                    "data-x": x[i],
                    "data-y": y[i],
                    "data-id": id[i],
                }
            ));
        }
        // for now we shove the shape legend in as if it were a point
        points.push(this.shaper.h_legend({
            title: this.columns.shape
        }));
        return points;
    }

    place_data(plot) {
        this.plot_element = plot;
        this.plot_element.style.setProperty("--obs-point-opacity",
                                            `${this.marker_opacity}%`);
        let x_scale = this.scales.x;
        let y_scale = this.scales.y;
        for (let point of plot.getElementsByClassName("obs-point")) {
            let cx = x_scale(point.dataset.x);
            let cy = y_scale(point.dataset.y);
            set_attrs(point, {
                x: cx - this.marker_size/2,
                y: cy - this.marker_size/2,
                width: this.marker_size,
                height: this.marker_size,
            });
        }

        let legend = plot.querySelector(":scope .legend");
        let bounds = plot.querySelector("#main-plot-data-bounds > rect");
        // TODO: this puts the legend in the upper left hand corner of the
        // main plot with no way to move it.  Make it draggable, and make it
        // possible to move it outside the plot area.
        MarkerScale.place_legend(legend, {
            x: bounds.x.animVal.value + 5,
            y: bounds.y.animVal.value + 5,
        });
    }

    select_points(plot, points) {
        let selected_ids = points.map((point) => point.dataset.id);

        for (let point of plot.getElementsByClassName("obs-point")) {
            if (selected_ids.includes(point.dataset.id)) {
                point.classList.add("selected");
            } else {
                point.classList.remove("selected");
            }
        }

        this.on_select_hook(selected_ids);
    }

    //
    // Axis controls
    //

    controls() {
        return [
            this.#axis_selector("x", true),
            this.#axis_selector("y", true),
            this.#marker_controls(),
            h_selectable_palette(["select-one", "zoom-box", "pan"]),
            h_action_palette(["zoom-plus", "zoom-minus", "autoscale"]),
        ];
    }

    controls_disabled(disabled, controls) {
        if (disabled)
            return;

        // select the "select-one" tool by default whenever the
        // main plot controls become enabled
        let buttons = controls.querySelectorAll(":scope button.tool-button-selectable");
        let select_one = null;
        for (let btn of buttons) {
            if (btn.classList.contains("selected"))
                // there is already a selected palette tool, don't change that
                return;
            if (btn.dataset.tool === "select-one") {
                select_one = btn;
            }
        }
        if (select_one != null)
            select_one.click();
    }

    // Generate the label for axis AXIS.
    axis_label(axis) {
        if (axis === "x" || axis === "y") {
            // This returns a lambda because columns[axis] can change, so
            // we want PlotPane to check for a change on every repaint.
            return () => this.columns[axis];
        }
        return "";
    }

    // Generate a menu for choosing what column of the data set is
    // displayed on axis AXIS.
    #axis_selector(axis, labeled) {
        let select_id = "axis-menu-main-"+axis;
        let select = h(
            "select",
            {
                "class": "plot-menu",
                "id": select_id,
                "onchange": (e) => this.#axis_selector_onchange(axis, e),
            },
            this.avail_columns[axis === "shape" ? "qual" : "quant"]
                .map((col) => {
                    let attrs = { value: col };
                    if (col == this.columns[axis]) {
                        attrs["selected"] = "selected";
                    }
                    return h("option", attrs, [col]);
                })
        );
        if (!labeled)
            return select;
        let label = h(
            "label", { "for": select_id }, [ `${axis} axis: ` ]
        );
        return h("div", { "class": "labeled-menu", }, label, select);
    }

    // Generate controls for marker aesthetics.
    #marker_controls() {
        // for now we just let you set fill color, shape, size, and
        // opacity to fixed values
        // const fill_id = "marker-fill-main";
        // const shape_id = "marker-shape-main";
        const size_id = "marker-size-main";
        const opacity_id = "marker-opacity-id";

        // const fill_change = (e) => {
        // };
        // const shape_change = (e) => {
        // };
        const size_change = (e) => {
            this.marker_size = +e.target.value;
            if (this.plot_element != null) {
                // changing the size requires us to re-place all the elements,
                // because of browsers not completely implementing SVG 2
                this.place_data(this.plot_element);
            }
        };
        const opacity_change = (e) => {
            this.marker_opacity = +e.target.value;
            if (this.plot_element != null) {
                this.plot_element.style.setProperty("--obs-point-opacity",
                                                    `${this.marker_opacity}%`);
            }
        };

        return h("fieldset", [
            h("legend", ["Markers"]),
            this.#axis_selector("shape", false),
            // h_labeled_knob(
            //     "marker-fill-main", "Fill:",
            //     h("select", {class: "plot-menu", onchange: fill_change}, [
            //         "blue", "yellow", "red", "light blue", "pink", "green"
            //     ].map(
            //         (color) => h("option",
            //                      { value: color.replace(/\s+/g, "") },
            //                      [ color ])
            //     ))),
            // h_labeled_knob(
            //     "marker-shape-main", "Shape:",
            //     h("select", {class: "plot-menu", onchange: shape_change}, [
            //         "circle", "square", "triangle up", "triangle down",
            //         "diamond", "star", "plus", "x", "asterisk",
            //     ].map(
            //         (shape) => h("option", { value: shape }, [ shape ])
            //     ))),
            h_labeled_knob(
                "marker-size-main", "Size:",
                h("input", {
                    type: "range",
                    min: 10, max: 80, value: 20,
                    onchange: size_change,
                })
            ),
            h_labeled_knob(
                "marker-size-main", "Opacity:",
                h("input", {
                    type: "range",
                    min: 1, max: 100, value: 100,
                    onchange: opacity_change,
                })
            ),
        ]);
    }

    // Event handler called when the column for AXIS is changed.
    #axis_selector_onchange(axis, event) {
        let target = event.target;
        let value = event.target.value;
        for (let option of target.querySelectorAll(":scope option")) {
            if (option.getAttribute("value") === value) {
                if (option.getAttribute("selected") == null) {
                    option.setAttribute("selected", "selected");
                }
            } else if (option.getAttribute("selected") != null) {
                option.removeAttribute("selected");
            }
        }
        this.columns[axis] = value;
        if (axis === "shape") {
            this.shaper = new MarkerScale(
                "main-shapes",
                this.qual_unique[value],
                {
                    class: "obs-point",
                }
            );
        }
        this.on_axis_change_hook(axis, value);
    }
}

export default MainDataSet;
