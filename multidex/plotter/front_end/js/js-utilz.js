/** Walk the object property graph rooted at SUBJECT, depth first,
 *  bottom up; call CALLBACK upon each property's value, working from
 *  leaves upward to the root.  CALLBACK will be called only once for
 *  each node, even if it has multiple in-edges.  CALLBACK *will* be
 *  called on values that are primitive, but not on null or undefined.
 *
 *  Returns SUBJECT.  CALLBACK's return value(s), if any, are ignored.
 *
 *  Loosely based on code samples from
 *  https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/Object/freeze#deep_freezing
 *  https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/WeakSet#detecting_circular_references
 */
export function walk_property_graph(subject, callback) {
    let processed = new WeakSet();
    let recursor = (subj) => {
        if (subj == null) // or undefined
            return;
        // Only objects, functions, and strings have own properties;
        // the own properties of a string are its individual characters,
        // which we don't want to call CALLBACK on.
        if (typeof subj === "object" || typeof subj === "function") {
            if (processed.has(subj))
                return;
            processed.add(subj);
            for (let val of Object.values(subj))
                recursor(val);
        }

        // But we *do* want to call CALLBACK on subj itself, even if it's
        // primitive.
        callback(subj);
    };
    recursor(subject);
    return subject;
}

/** Recursively apply Object.freeze to the object graph rooted at OBJ.  */
export function deepfreeze(obj) {
    return walk_property_graph(obj, (val) => {
        // freezing a primitive silently has no effect, but there are
        // a handful of object types that make Object.freeze throw a
        // TypeError.
        try {
            Object.freeze(val);
        } catch (e) {
        }
    });
}

/** Set each property of ATTRS (a key-value dictionary) as a DOM
 *  attribute (*not* a DOM property) of ELEMENT.
 */
export function set_attrs(element, attrs) {
    for (let [attr, val] of Object.entries(attrs)) {
        element.setAttribute(attr, val);
    }
}

/** Throw an error because an abstract method named NAME was called
 *  (i.e. some subclass neglected to override something it should have).
 */
export function abstract_method(name) {
    throw new TypeError(`abstract method ${name} was called`);
}

/** If ITEM is neither null nor undefined, append it to ARRAY.
 *  Otherwise do nothing.
 */
export function push_nonnull(array, item) {
    if (item != null)
        array.push(item);
}

/** Fetch URL and interpret the response as JSON. */
export async function fetch_json(url) {
    let resp = await fetch(url, { headers: { Accept: "application/json" } });
    if (!resp.ok) {
        throw new Error(`${resp.url}: ${resp.status} ${resp.statusText}`);
    }
    return await resp.json();
}

/** Fetch URL and interpret the response as an SVG document. */
export async function fetch_svg(url) {
    let resp = await fetch(url, { headers: { Accept: "image/svg+xml" } });
    if (!resp.ok) {
        throw new Error(`${resp.url}: ${resp.status} ${resp.statusText}`);
    }
    return (new DOMParser()).parseFromString(
        await resp.text(),
        resp.headers.get("Content-Type") ?? "image/svg+xml"
    );
}

// Local Variables:
// js2-additional-externs: ("DOMParser")
// End:
