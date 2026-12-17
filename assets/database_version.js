(() => {
    const preferenceKey = "bslvc-database-version";
    const plotIdentityKey = "bslvc-plot-database-identity";
    let activeVersion;
    let activeIdentity;

    window.bslvcDatabase = {
        initialize(identities) {
            if (activeVersion !== undefined) return;
            const requested = sessionStorage.getItem(preferenceKey);
            activeVersion = Object.hasOwn(identities, requested) ? requested : "latest";
            activeIdentity = identities[activeVersion];
            const identity = `${activeVersion}:${activeIdentity}`;
            if (sessionStorage.getItem(plotIdentityKey) !== identity) {
                for (const id of [
                    "last-rendered-item-plot",
                    "last-rendered-umap-plot",
                    "last-sociodemographic-settings",
                ]) {
                    sessionStorage.removeItem(id);
                    sessionStorage.removeItem(`${id}-timestamp`);
                }
                sessionStorage.setItem(plotIdentityKey, identity);
            }
            sessionStorage.setItem(preferenceKey, activeVersion);
        },
        scopeRequest(payload) {
            payload.database_version = activeVersion;
            payload.database_identity = activeIdentity;
        },
    };

    window.dash_clientside = window.dash_clientside || {};
    window.dash_clientside.databaseVersion = {
        select(version, options) {
            if (version && version !== activeVersion && options.some(option => option.value === version)) {
                // Reload so pending callbacks can only update the old document.
                sessionStorage.setItem(preferenceKey, version);
                window.location.reload();
                return [window.dash_clientside.no_update, window.dash_clientside.no_update];
            }
            const active = options.find(option => option.value === activeVersion);
            return [active.value, active.label];
        },
    };
})();
