import h from "hscrpt";
import ICON_SPECS from "toolbar-icons";

// Toolbar buttons and button groups.

/** A toolbar tool that does something immediately when clicked.  ICON
 *  must be the name of an icon from "toolbar-icons", and ONCLICK may
 *  be an event handler which will be called (directly by the browser)
 *  when the button is triggered.  EXTRA_ATTRS are optional
 *  key-value dictionaries of extra attributes to apply to the button
 *  element, obeying the same rules as attribute dictionary arguments
 *  to h().
 */
export function h_action_tool(icon, onclick, ...extra_attrs) {
    let spec = ICON_SPECS[icon];
    if (spec == null)
        throw new Error(`unknown toolbar button icon: ${icon}`);

    let attrs = {
        "type": "button",
        "class": `tool-button tool-${icon}`,
        "title": spec.label,
        "data-tool": icon,
    };
    // watch out! the ordering of unshifts is critical
    if (typeof onclick === "function") {
        attrs.onclick = onclick;
        extra_attrs.unshift(attrs);
    } else {
        extra_attrs.unshift(attrs);
        extra_attrs.unshift(onclick);
    }
    return h("button", ...extra_attrs, [
        h("svg", {
            "class": "tool-icon",
            "attr-width":  "100",
            "attr-height": "100",
            "attr-viewBox": "0 0 100 100",
        }, [
            h("path", { "attr-d": spec.d }),
        ]),
    ]);
}

/** A palette of toolbar tools, all of which do something when clicked.
 *  This is just to facilitate visual grouping of tools.
 *
 *  ICONS must be a list of icon names from "toolbar-icons".
 *  ONCLICK may be an event handler for the "click" event; if present it
 *  will be attached to the palette wrapper element, not to individual
 *  buttons (use event.target to tell which button was pushed).
 *  EXTRA_ATTRS work the same way as in h_action_tool(), but they are
 *  applied to the palette wrapper element, not the individual buttons.
 */
export function h_action_palette(icons, onclick, ...extra_attrs) {
    let attrs = {
        class: "tool-palette",
    };
    // watch out! the ordering of unshifts is critical
    if (typeof onclick === "function") {
        attrs.onclick = onclick;
        extra_attrs.unshift(attrs);
    } else {
        extra_attrs.unshift(attrs);
        extra_attrs.unshift(onclick);
    }

    return h("div", ...extra_attrs, icons.map(
        (icon) => h_action_tool(icon)
    ));
}

/** A palette of toolbar tools, at most one of which is selected at any
 *  time, but which don't do anything immediately when you click them
 *  (you select one and then apply it to something else).
 *
 *  When a palette tool is selected or deselected, a custom event called
 *  "paletteSelect" is fired at the button element for the selected tool,
 *  or at the palette wrapper element if all the palette's tools are now
 *  deselected.  The event's "detail" is an object with three properties:
 *  "tool" is the button object for the tool that is now selected (or null
 *  if nothing is now selected), "prev" is the button object for the
 *  tool that was selected (or null if nothing was previously selected),
 *  and "cause" is the original event object triggering the selection
 *  change (which will not propagate past the palette wrapper element).

 *
 *  ICONS must be a list of icon names from "toolbar-icons".
 *  ONSELECT may be an event handler for the "paletteSelect" event;
 *  if present it will be attached to the palette wrapper element.
 *  EXTRA_ATTRS work the same way as in h_action_tool(), but they are
 *  applied to the palette wrapper element, not the individual buttons.
 */
export function h_selectable_palette(icons, onselect, ...extra_attrs) {
    let on_palette_click = (event) => {
        let tool = event.target;
        let prev = tool.parentElement.querySelector(
            ":scope > button.tool-button-selectable.selected"
        );
        if (prev === tool) {
            // clicking the same button again, deselect it
            tool = null;
        }

        if (prev != null)
            prev.classList.remove("selected");
        if (tool != null)
            tool.classList.add("selected");

        event.stopPropagation();

        let selectEvent = new CustomEvent("paletteSelect", {
            bubbles: true,
            detail: {
                cause: event,
                tool,
                prev,
            }
        });
        (tool ?? event.currentTarget).dispatchEvent(selectEvent);
    };

    let attrs = {
        class: "tool-palette",
        onclick: on_palette_click,
    };
    if (typeof onselect === "function") {
        attrs.onpaletteSelect = onselect;
    } else {
        extra_attrs.unshift(onselect);
    }

    return h("div", attrs, ...extra_attrs, icons.map(
        (icon) => h_action_tool(icon, "tool-button-selectable")
    ));
}

/** A control knob of some kind with an associated label.
 *  Caller is responsible for defining what the knob actually _is_; this
 *  just handles putting it in a wrapper <div> together with its <label>.
 *
 *  The ID argument must be unique in the entire application.
 */
export function h_labeled_knob(id, label_text, knob) {
    knob.id = id;
    return h("div", "labeled-knob", [
        h("label", { "for": id }, [ label_text ]),
        knob,
    ]);
}
