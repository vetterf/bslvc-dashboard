(function () {
    "use strict";

    function updateCounts(checked, data, weightedLeaves) {
        if (!Array.isArray(data)) return window.dash_clientside.no_update;
        const selectedValues = new Set(checked || []);
        let changed = false;

        function visit(node, parentSelected) {
            const selected = parentSelected || selectedValues.has(node.value);
            const isGroup = Array.isArray(node.children);
            const label = typeof node.label === "string" ? node.label : "";
            const countSuffix = /\s*\((\d+)(?:\s*\/\s*(\d+))?\)$/;
            const match = label.match(countSuffix);
            let total = 0;
            let count = 0;
            let children = node.children;

            if (isGroup) {
                children = node.children.map(child => {
                    const result = visit(child, selected);
                    total += result.total;
                    count += result.count;
                    return result.node;
                });
            } else {
                total = weightedLeaves && match ? Number(match[2] || match[1]) : 1;
                count = selected ? total : 0;
            }

            let newLabel = node.label;
            if ((isGroup || weightedLeaves) && match) {
                newLabel = `${label.slice(0, match.index)} (${count}/${total})`;
            }
            const childrenChanged = isGroup && children.some((child, i) => child !== node.children[i]);
            if (newLabel !== node.label || childrenChanged) {
                changed = true;
                return {node: {...node, label: newLabel, ...(isGroup ? {children} : {})}, total, count};
            }
            return {node, total, count};
        }

        const updated = data.map(node => visit(node, false).node);
        return changed ? updated : window.dash_clientside.no_update;
    }

    window.dash_clientside = Object.assign({}, window.dash_clientside, {
        treeSelectionCounts: {
            items: (checked, data) => updateCounts(checked, data, false),
            participantsByYear: (checked, data) => updateCounts(checked, data, true),
        },
    });
}());
