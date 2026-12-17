import dash_mantine_components as dmc
from dash import register_page, dcc
from dash_iconify import DashIconify
from version import __version__

register_page(__name__, path="/about", name="About")

layout = dmc.Container([
    dmc.Card([
        # Main Title
        dmc.Group([
            DashIconify(icon="tabler:info-square", width=32, color="#228be6"),
            dmc.Title("About the BSLVC Dashboard", order=2)
        ], gap="sm", mb="lg"),
        
        # Introduction
        dmc.Text(
            "The BSLVC Dashboard is an interactive web application for exploring and analyzing data from the Bamberg Survey of Language Variation and Change. "
            "It provides researchers with tools for visualizing lexical and grammatical variation across varieties of English.",
            size="md",
            mb="xl"
        ),
        
        # Project Homepage Section
        dmc.Card([
            dmc.Group([
                dmc.ThemeIcon(
                    DashIconify(icon="tabler:world", width=20),
                    size="lg",
                    radius="md",
                    variant="light",
                    color="blue"
                ),
                dmc.Title("Project Information", order=4)
            ], gap="sm", mb="md"),
            dmc.Text(
                """The BSLVC project investigates the use of lexical and grammatical structures in varieties of English. Its overarching goal is to identify (supra-)
regional patterns, globalization trends and sociolinguistic variation through the systematic description, profiling and
comparison of questionnaire data. The survey elicits
sociodemographic data, informant ratings for lexical preferences and intuition-based usage ratings for a broad range of grammatical structures, including over 50 features from the
electronic World Atlas of Varieties of English (https://ewave-atlas.org/).

For more information, please visit the project homepage.
""",
                mb="sm"
            ),
            dmc.Anchor(
                dmc.Button(
                    "Visit Project Homepage",
                    leftSection=DashIconify(icon="tabler:external-link", width=16),
                    variant="light",
                    color="blue"
                ),
                href="https://www.uni-bamberg.de/en/eng-ling/forschung/the-bslvc-project-dfg-funded/",
                target="_blank",
                style={"textDecoration": "none"}
            )
        ], p="md", withBorder=True, radius="md", mb="xl", style={"backgroundColor": "#f8f9fa"}),
        
        # Citation Section
        dmc.Card([
            dmc.Group([
                dmc.ThemeIcon(
                    DashIconify(icon="tabler:quote", width=20),
                    size="lg",
                    radius="md",
                    variant="light",
                    color="green"
                ),
                dmc.Title("How to Cite", order=4)
            ], gap="sm", mb="md"),
            dmc.Text(
                "If you use the BSLVC Dashboard or data from the BSLVC project in your research, please cite it as follows:",
                mb="md"
            ),
            
            # Dashboard Citation
            dmc.Stack([
                dmc.Text("Dashboard Citation:", fw=600, size="sm"),
                dmc.Text(
                    f"Vetter, Fabian. 2026. BSLVC Dashboard (version {__version__}). https://doi.org/10.5281/zenodo.23916143",
                ),
                
                dmc.Space(h="md"),
                
                # Corpus Citation
                dmc.Text("Data Set Citation:", fw=600, size="sm"),
                dmc.Text(
                    "Krug, Manfred & Fabian Vetter. 2026. The Bamberg Survey of Language Variation and Change. Zenodo. DOI: 10.5281/zenodo.20157295",
                ),
                
                dmc.Space(h="md"),
            ], gap="xs")
        ], p="md", withBorder=True, radius="md", mb="xl", style={"backgroundColor": "#f8f9fa"}),
        
        # Contact Information
        dmc.Card([
            dmc.Group([
                dmc.ThemeIcon(
                    DashIconify(icon="tabler:mail", width=20),
                    size="lg",
                    radius="md",
                    variant="light",
                    color="orange"
                ),
                dmc.Title("Contact & Support", order=4)
            ], gap="sm", mb="md"),
            dmc.Text(
                "For questions, feedback, or support regarding the BSLVC Dashboard, please contact the project team through the project homepage."
            )
        ], p="md", withBorder=True, radius="md", style={"backgroundColor": "#f8f9fa"}),
        
    ], withBorder=True, shadow="sm", radius="md", p="md", mb="lg")
], fluid=True)
