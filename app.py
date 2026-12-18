#### BSLVC Interactive Data Dashboard ####

# Configure environment for Docker compatibility
import os
import tempfile

# Set matplotlib cache directory to avoid permission issues in Docker
os.environ.setdefault('MPLCONFIGDIR', os.path.join(tempfile.gettempdir(), 'matplotlib'))
# Ensure matplotlib uses a writable cache directory
if not os.path.exists(os.environ['MPLCONFIGDIR']):
    os.makedirs(os.environ['MPLCONFIGDIR'], exist_ok=True)

# to do:
# getGroupingsforCache => returns dict, should return dataframe, so that it can be converted to json
# Add tab for auxiliary plots ("Age/gender","distinct items")
# Add Card for better visualization
# move setting from grid to aside (works better on smaller screens)
# Add a "loading" spinner

import os
import dash

from dash import Dash,_dash_renderer, html, dcc, Input, Output, State, page_container, callback, get_relative_path,DiskcacheManager, CeleryManager, ctx, ClientsideFunction
from dataclasses import dataclass

import io

import plotly.express as px
import pandas as pd


from sqlalchemy import create_engine
import dash_bootstrap_components as dbc
from dash_bootstrap_templates import load_figure_template
import dash_mantine_components as dmc
from dash_iconify import DashIconify
import pages.data.retrieve_data as rd
from dash.exceptions import PreventUpdate
from uuid import uuid4
import diskcache
import pickle
import json
from flask import abort, g, request
from version import __version__
from pages.data.database_versions import database_scope, discover_database_versions
from pages.data.select_options import ordered_select_options

############################################################################################################

dash._dash_renderer._set_react_version("19.2.4")
launch_uid = uuid4()

DATABASE_VERSIONS = discover_database_versions(rd.Conf.sqliteFile)
DATABASE_IDENTITIES = {version.key: version.identity for version in DATABASE_VERSIONS}

def get_icon(icon):
    return DashIconify(icon=icon, height=16)

cache = diskcache.Cache("./cache")
background_callback_manager = DiskcacheManager(
    cache, cache_by=[lambda: launch_uid], expire=600
)

def _is_url_cache_clear_enabled():
    """Enable URL-triggered cache clear only when explicitly configured."""
    return os.environ.get("ENABLE_URL_CACHE_CLEAR", "false").strip().lower() in {"1", "true", "yes", "on"}


def clear_all_caches(source="manual", clear_umap_presets=True):
    """Clear server-side caches used by the dashboard."""
    # Clear main diskcache
    try:
        cache.clear()
        print(f"Main cache cleared via {source}")
    except Exception as e:
        print(f"Error clearing main cache via {source}: {e}")

    # Try to clear plot cache if available
    try:
        from pages.data.umap_background import plot_cache
        plot_cache.clear()
        print(f"Plot cache cleared via {source}")
    except ImportError:
        print(f"Plot cache not available for clearing via {source}")
    except Exception as e:
        print(f"Error clearing plot cache via {source}: {e}")

    # Optional: clear persisted UMAP presets directory
    if clear_umap_presets:
        try:
            import shutil
            umap_presets_dir = os.path.join("pages", "data", "umap_presets")
            if os.path.exists(umap_presets_dir):
                # Remove all files in the directory but keep the directory
                for filename in os.listdir(umap_presets_dir):
                    file_path = os.path.join(umap_presets_dir, filename)
                    if os.path.isfile(file_path):
                        os.remove(file_path)
                    elif os.path.isdir(file_path):
                        shutil.rmtree(file_path)
                print(f"UMAP presets directory cleared via {source}")
            else:
                print(f"UMAP presets directory does not exist (source: {source})")
        except Exception as e:
            print(f"Error clearing UMAP presets directory via {source}: {e}")


def invalidate_cache_if_requested():
    """Check for cache invalidation URL parameter and clear cache if requested"""
    if not _is_url_cache_clear_enabled():
        return False

    try:
        # Check if the clear_cache parameter is present in the URL
        if request and request.args.get('clear_cache') == 'true':
            clear_all_caches(source="URL parameter", clear_umap_presets=True)
            return True
    except Exception as e:
        print(f"Error clearing cache: {e}")
        # If we can't access request (e.g., during initialization), just continue
        pass
    return False

app = Dash(
    __name__,
    external_stylesheets=dmc.styles.ALL, 
    use_pages=True,
    suppress_callback_exceptions=True,
    background_callback_manager=background_callback_manager,
    assets_folder=os.environ.get('ASSETS_FOLDER', 'assets'),
    assets_ignore='.*\\.db$|.*\\.sqlite$|.*\\.sqlite3$|data/.*',
    hooks={
        "layout_pre": f"() => window.bslvcDatabase.initialize({json.dumps(DATABASE_IDENTITIES)})",
        "request_pre": "payload => window.bslvcDatabase.scopeRequest(payload)",
    },
)
app.title = 'BSLVC Dashboard'
server = app.server


@server.cli.command("clear-cache")
def clear_cache_command():
    """Clear server-side caches (development/admin command)."""
    clear_all_caches(source="CLI command", clear_umap_presets=True)

# Add cache invalidation middleware
@server.before_request
def check_cache_invalidation():
    invalidate_cache_if_requested()

# Block direct access to database files
@server.before_request
def block_database_access():
    """Prevent direct access to database files via HTTP requests"""
    # Get the requested path
    path = request.path
    
    # Block access to database files
    if path.endswith('.db') or path.endswith('.sqlite') or path.endswith('.sqlite3'):
        abort(404)
    
    # Block access to data directory
    if '/assets/data/' in path:
        abort(404)


@server.before_request
def select_database_for_dash_request():
    if request.method != "POST" or not request.path.endswith("/_dash-update-component"):
        return

    payload = request.get_json()
    if not isinstance(payload, dict):
        abort(400, description="Malformed callback payload.")

    version_key = payload.get("database_version", "latest")
    if not isinstance(version_key, str) or version_key not in DATABASE_IDENTITIES:
        abort(400, description="Unknown database version.")
    if "database_identity" in payload and payload["database_identity"] != DATABASE_IDENTITIES[version_key]:
        abort(409, description="The database snapshot changed. Reload the dashboard.")
    scope = database_scope(version_key, rd.Conf.sqliteFile)
    scope.__enter__()
    g.database_scope = scope


@server.teardown_request
def reset_database_after_dash_request(error=None):
    scope = g.pop("database_scope", None)
    if scope is not None:
        scope.__exit__(None, None, None)

def create_main_link(icon, label, href):
    return dmc.Anchor(
        dmc.Group(
            [
                DashIconify(
                    icon=icon,
                    width=23,
                ) if icon else None,
                dmc.Text(label, size="sm"),
            ]
        ),
        # use get_relative_path when hosting to services like
        # Dash Enterprise or pycafe that uses pathname prefixes.
        # See the dash docs for mor info
        href=get_relative_path(href),
        variant="text",
        mb=5,
        underline=False,
    )



navbar = dmc.AppShellNavbar(
            id="navbar",
            children=[
            dmc.Select(
                id="database-version-select",
                label="Database version",
                data=ordered_select_options(
                    [{"label": version.label, "value": version.key} for version in DATABASE_VERSIONS],
                    "latest",
                ),
                allowDeselect=False,
                size="xs",
                description="Switching clears selections and plots.",
                mb="md",
            ),
            dmc.NavLink(
                label="Home",
                href="/",
                leftSection=get_icon(icon="tabler:home"),
                active="partial",
            ),
            dmc.NavLink(
                label="Getting Started",
                href="/getting-started",
                leftSection=get_icon(icon="tabler:rocket"),
                disabled=False,
                active="partial", 
            ),
            dmc.NavLink(
                label="About",
                href="/about",
                leftSection=get_icon(icon="tabler:info-square"),
                disabled=False,
                active="partial", 
            ),
            dmc.Divider(label="Data & Analysis", labelPosition="left", mt="md", mb="xs"),
            dmc.NavLink(
                label="Data Overview",
                href="/data-overview",
                leftSection=get_icon(icon="tabler:database"),
                active="partial",
            ),
            dmc.NavLink(
                label="Grammar Sets",
                href="/grammar",
                leftSection=get_icon(icon="tabler:library"),
                active="partial",                                                                                                                                                    
            ),
            dmc.NavLink(
                label="Lexical Sets",
                href="/lexical",
                leftSection=get_icon(icon="tabler:book-2"),
                active="partial",
            ),
            dmc.Divider(label="External resources", labelPosition="left", mt="md", mb="xs"),
            dmc.Anchor(
                dmc.NavLink(
                    label="Documentation",
                    leftSection=get_icon(icon="tabler:book-2"),
                ),
                href="https://vetterf.github.io/bslvc-dashboard",
                target="_blank",
                underline=False
            ),
            dmc.Anchor(
                dmc.NavLink(
                    label="Github Repository",
                    leftSection=get_icon(icon="tabler:code"),
                ),
                href="https://github.com/vetterf/bslvc-dashboard",
                target="_blank",
                underline=False
            ),
            dmc.Anchor(
                dmc.NavLink(
                    label="Zenodo",
                    leftSection=get_icon(icon="tabler:folder"),
                ),
                href="https://zenodo.org/records/23916143",
                target="_blank",
                underline=False
            ),
            dmc.Anchor(
                dmc.NavLink(
                    label="BSLVC Project Homepage",
                    leftSection=get_icon(icon="tabler:external-link"),
                ),
                href="https://www.uni-bamberg.de/en/eng-ling/forschung/the-bslvc-project-dfg-funded/",
                target="_blank",
                underline=False
            ),
            dmc.Anchor(
                dmc.NavLink(
                    label="Database (Zenodo)",
                    leftSection=get_icon(icon="tabler:database-export"),
                ),
                href="https://zenodo.org/records/20157295",
                target="_blank",
                underline=False
            ),
            ],
            p="xs",
            style={"overflowY": "auto", "overflowX": "hidden", "z-index": "auto", "padding-bottom": "60px"}
        )


header = dmc.Group(children=[
                      dmc.Group(
                          children=[
                                dmc.ActionIcon(
                                    DashIconify(icon="tabler:layout-sidebar-left-collapse", width=20),
                                    id="mobile-burger",
                                    variant="subtle",
                                    size="lg",
                                    hiddenFrom="sm",
                                ),
                                dmc.ActionIcon(
                                    DashIconify(icon="tabler:layout-sidebar-left-collapse", width=20),
                                    id="desktop-burger",
                                    variant="subtle",
                                    size="lg",
                                    visibleFrom="sm",
                                    style={"left": "10px", "top": "10px", "position": "absolute"}
                                ),
                              dmc.Group(
                                  children=[
                                      dmc.Image(
                                          src="/assets/img/bslvc_logo.png",
                                          h=40,
                                          w="auto",
                                          fit="contain",
                                      ),
                                      dmc.Text(
                                          "Bamberg Survey of Language Variation and Change", 
                                          c="black", 
                                          style={"marginBottom": "-2px"},
                                          className="mantine-Accordion-label"  # use the accordeon label class for consistent font
                                      )
                                  ],
                                  gap="xs",
                                  align="flex-end",
                                  style={"paddingLeft": "20px"}
                              ),
                              ],align="center",justify="flex-start", gap="sm")
                ],
                h="100%",
                px="sm",
                align="center",
                justify="flex-start",
            )

app_shell = dmc.AppShell(
    [
        dmc.AppShellHeader(header, px=25,
                bg="#f8f8f8"),
        navbar,
        dmc.AppShellMain(page_container),
        dmc.AppShellFooter(
            dmc.Group(
                [
                    dmc.Text([
                        "Copyright © 2026 by ",
                        dmc.Anchor(
                            "Fabian Vetter",
                            href="https://www.uni-bamberg.de/en/eng-ling/staff/fabian-vetter/",
                            target="_blank",
                            c="blue"
                        ),
                        " | Licensed under ",
                        dmc.Anchor(
                            "MIT License",
                            href="https://opensource.org/licenses/MIT",
                            target="_blank",
                            c="blue"
                        ),
                        " | ",
                        dmc.Anchor(
                            "Chair of English Linguistics",
                            href="https://www.uni-bamberg.de/en/eng-ling/",
                            target="_blank",
                            c="blue"
                        ),
                        " @ ",
                        dmc.Anchor(
                            "University of Bamberg",
                            href="https://www.uni-bamberg.de",
                            target="_blank",
                            c="blue"
                        ),
                        " | ",
                        dmc.Anchor(
                            "DFG Grant: 548274092",
                            href="https://www.dfg.de/en",
                            target="_blank",
                            c="blue"
                        ),
                        " | ",
                        dmc.Anchor(
                            "Privacy",
                            href="/privacy",
                            c="blue"
                        ),
                        f" | v{__version__} (DB: ",
                        html.Span(DATABASE_VERSIONS[0].version, id="active-database-version"),
                        ")",
                    ], size="xs", c="dimmed"),
                ],
                justify="center",
                align="center",
                h="100%"
            ),
            h=40,
            px="sm"
        )
    ],
    header={"height": 50},
    navbar={
        "width": 200,
        "breakpoint": "sm",
        "collapsed": {"mobile": True},
    },
    footer={
        "breakpoint": "sm",
        "collapsed": {"desktop": False, "mobile": True},
    },
    id="appshell", padding="xs"
)


app.layout = dmc.MantineProvider(
    [
        dcc.Location(id="url", refresh=False),
        dcc.Store(id="cache-status", storage_type="session", data={"cleared": False}),
        dcc.Store(id="theme-store", storage_type="session", data="light"),
        dcc.Store(id="group-color-palette", storage_type="local"),
        dcc.Store(id='GrammarData', data=[{'imputed':[],'normal':[]}],storage_type='memory'),
        dcc.Store(id='LexcialData', data=[{'imputed':[],'normal':[]}],storage_type='memory'),
        dcc.Store(id='SurveyCount', data=[],storage_type='memory'),
        dcc.Store(id='AllData', data=[],storage_type='memory'),
        dcc.Store(id="grammar_running",storage_type='memory'),
        dcc.Store(id="home_running",storage_type='memory'),
        dcc.Store(id="lexical_running",storage_type='memory'),
        dcc.Store(id="navbar-opened", data=False, storage_type='session'),
        dmc.NotificationProvider(),
        app_shell
    ],
    id="mantine-provider",
     forceColorScheme="light",
     theme={
         "primaryColor": "indigo",
         "colors":{
            "indigo": [
                "#e9f1f8",
                "#cee1ee",
                "#aacbe2",
                "#86b6d6",
                "#62a0ca",
                "#418bbf",
                "#1f77b4",
                "#1b699e",
                "#185a89",
                "#144c73",
                ],
            "blue": [
                "#e9f1f8",
                "#cee1ee",
                "#aacbe2",
                "#86b6d6",
                "#62a0ca",
                "#418bbf",
                "#1f77b4",
                "#1b699e",
                "#185a89",
                "#144c73",
                ]
         },
         "fontFamily": "'Inter', sans-serif",
         "components": {
             "Button": {"defaultProps": {"fw": 400}},
             "Alert": {"styles": {"title": {"fontWeight": 500}}},
             "AvatarGroup": {"styles": {"truncated": {"fontWeight": 500}}},
             "Badge": {"styles": {"root": {"fontWeight": 500}}},
             "Progress": {"styles": {"label": {"fontWeight": 500}}},
             "RingProgress": {"styles": {"label": {"fontWeight": 500}}},
             "CodeHighlightTabs": {"styles": {"file": {"padding": 12}}},
             "Table": {
                 "defaultProps": {
                     "highlightOnHover": True,
                     "withTableBorder": True,
                     "verticalSpacing": "sm",
                     "horizontalSpacing": "sm",
                 }
             },
         },
     },
)

app.clientside_callback(
    ClientsideFunction(namespace="databaseVersion", function_name="select"),
    Output("database-version-select", "value"),
    Output("active-database-version", "children"),
    Input("database-version-select", "value"),
    State("database-version-select", "data"),
)

@callback(
    Output("appshell", "navbar"),
    Input("mobile-burger", "n_clicks"),
    Input("desktop-burger", "n_clicks"),
    State("appshell", "navbar"),
)
def toggle_navbar(mobile_clicks, desktop_clicks, navbar):
    """Toggle navbar collapsed state based on which button was clicked"""
    triggered = ctx.triggered_id
    
    # Initialize collapsed dict if needed
    if "collapsed" not in navbar:
        navbar["collapsed"] = {"mobile": True, "desktop": False}
    
    if triggered == "mobile-burger" and mobile_clicks:
        navbar["collapsed"]["mobile"] = not navbar["collapsed"].get("mobile", True)
    elif triggered == "desktop-burger" and desktop_clicks:
        navbar["collapsed"]["desktop"] = not navbar["collapsed"].get("desktop", False)
    
    return navbar

@callback(
    Output("cache-status", "data"),
    Input("url", "search"),
    State("cache-status", "data"),
    prevent_initial_call=False
)
def handle_cache_invalidation(search, cache_status):
    """Handle cache invalidation via URL parameter"""
    if not _is_url_cache_clear_enabled():
        return cache_status

    if search and "clear_cache=true" in search:
        try:
            clear_all_caches(source="URL parameter callback", clear_umap_presets=True)
            return {"cleared": True, "timestamp": str(pd.Timestamp.now())}
        except Exception as e:
            print(f"Error clearing cache: {e}")
            return cache_status
    return cache_status


if __name__ == '__main__':
    app.run()