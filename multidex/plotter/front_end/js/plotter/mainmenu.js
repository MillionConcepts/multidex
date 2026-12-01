import h from "hscrpt";

/** The top menu bar only includes controls and displays that affect
 *  the whole application.
 */
export class MainMenu {
    #container;
    constructor(container) {
        this.#container = container;
        container.replaceChildren(
            h("div", { "class": "mock", "id": "dataset" }, [ "UnknownCAM" ]),
            h("div", { "class": "mock menu-block", "id": "state-save-load" }, [
                h("label", { "for": "state-save-load-what" }, [ "State: " ]),
                h("input", { "type": "file", "id": "state-save-load-what" }),
                h("div", { "class": "menu-button-stack" }, [
                    h("button", { "type": "button", "id": "state-save" }, [ "Save" ]),
                    h("button", { "type": "button", "id": "state-load" }, [ "Load" ]),
                ]),
            ]),
            h("div", { "class": "mock menu-block", "id": "export" }, [
                h("label", { "for": "export-what" }, [ "Export: " ]),
                h("input", { "type": "file", "id": "export-what" }),
                h("div", { "class": "menu-button-stack" }, [
                    h("button", { "type": "button", "id": "export-csv" }, [ "CSV" ]),
                    h("button", { "type": "button", "id": "export-svg" }, [ "Plot" ]),
                ]),
            ]),
        );
    }
}
export default MainMenu;
