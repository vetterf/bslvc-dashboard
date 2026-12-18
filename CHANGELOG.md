# Changelog

All notable changes to the BSLVC Dashboard will be documented in this file.

## Unreleased

### Added
- **Confidence interval methods**: Grammar item and group-comparison plots and Lexical plots can use Student's t or a 2,000-resample participant bootstrap as alternatives to the existing normal approximation. CI-bearing data exports record the selected method.

## [0.3.2]

### Added
- **Database version selector**: Switch between installed BSLVC releases from the sidebar. The choice is kept per browser tab, and switching clears selections and plots. Data Overview, Grammar Sets, Lexical Sets, and downloads use the selected snapshot.
- **Database archives**: Docker images and desktop builds include BSLVC v.1.0, v.1.2, and v.1.3 alongside the latest database. Local installations can opt in by placing the archive files next to the latest file.

## [0.3.1]

### Added
- **Selection trees**: Group labels show selected and total counts, updated via client-side callbacks.
- **Participant selection**: Balance the current selection by variety without adding unselected participants.
- **Neighbourhood purity in 'Participant Similarity' mode**: Neighbourhood purity describes how often neighbours in the original imputed rating space share a variety or variety type. Includes group-specific chance levels, neighbour composition, optional point sizing and coordinate exports.
- **Mean (written-spoken comparison)**: Plot twin means together without confidence intervals. Dashed lines indicate lower spoken means and solid lines indicate higher spoken means.
- **Twin difference sorting**: Sort the written-spoken comparison by equally weighted group differences, using twins even when they are not selected.

### Changed
- **Item ratings**: The default mean and confidence-interval plot now uses vertically dodged groups on shared item labels to reduce overplotting.
- **Group Comparison**: Uses Kruskal-Wallis ε² as the sole item-ordering method. Removed Random Forest controls and classifier diagnostics; the ranked table remains downloadable as CSV.
- **Group colors**: User can now manually specify HEX codes.

### Fixed
- **Paste settings**: Participant selections are retained when restoring settings without changing participant-source switches.
- **Perceptual Scale**: "Many" now maps to 83% not, 81%.
- **Copy & paste settings**: Now includes colors and recently added controls.

## [0.3.0] - 2026-11-11

### Changed
- **Diverging stacked bars**: The white circle marks the 50th percentile of each item-group distribution. Hovering shows the numerical median and response count; the median includes all responses even when ratings are hidden in the legend.
- **UMAP hover**: Participant details now include languages used at home and each parent's native language, including in coordinate exports.
### Fixed
- **Grammar item selection**: Updated row-selection configuration for AG Grid so highlighted table rows can be selected or deselected in the grammar item tree.
- **Diverging stacked bars**: Corrected the neutral segment placement for item differences and the rating categories for perceptual-scale plots when displaying separate modes.

## [0.2.9] - 2026-11-10

### Added
- **Group Colors**: New collapsible panel in the options bar of the Grammar and Lexical pages to choose colors for varieties, genders and (UMAP only) variety types. Applied client-side without re-rendering, remembered in the browser (localStorage), with a reset button. Available for UMAP (Variety / Variety type / Gender), grammar mean and participant-mean plots, and lexical plots grouped by variety or gender; disabled for other color settings.
- **Group Colors for "Group by: Variety type"**: Item rating plots grouped by variety type can now be recolored too (defaults match the UMAP: ENL blue, ESL orange, EFL green).
- **Lexical dot plot**: New default lexical plot type showing mean rating with 95% CI per item and group (Variety or Gender), pooled across age groups. American labels left, British labels on a mirrored right axis, x-axis -2 to +2 with a muted zero line.
- **UMAP comparison**: Comparison plot reuses the UMAP colors (including custom ones). Without custom groups, groups follow the UMAP color setting when "Compare" is clicked (Variety, Variety type or Gender).

### Changed
- **Lexical switches client-side**: "Show 95% confidence bands" and "Fade markers by NX share" now toggle instantly in the browser instead of re-rendering; NX fade also works for the dot plot.
- **Lexical defaults**: Confidence bands and NX marker fading are off by default; dot-plot confidence intervals remain visible.
- **Lexical controls**: Controls that do not apply to the selected plot type (e.g. "No grouping", trend sort, time axis, facet columns for the dot plot) are hidden or disabled from the start.
- **Lexical performance**: Vectorized aggregation and bulk array preparation for faceted plots, omitting empty traces; dot plots avoid repeated item scans and unnecessary full-dataframe copies.
- **Comparison view**: Group Colors panel explains that colors can only be changed in the UMAP view.
- **Privacy statement**: Documents the group color palette stored in localStorage.

## [0.2.8] - 2026-11-03

### Added
- *CITATION.cff*: Added citation file for switch from OSF to Zenodo

### Changed
- *Updated packages*: Updated packages and requirements, updated docker image (python update, bookworm to trixie)
- *Minor fixes*: Minor fixes related to the update of dash mantine components to 3.0.0
- *Replaced OSF link*: Replaced OSF link with Zenodo link in sidebar

## [0.2.7] - 2026-09-03

### Added
- **Three new lexical plot types**: 
  - "Averaged across items": Single line plot showing item-weighted average ratings across all lexical items
  - "Heatmap": Items (Y-axis) × Varieties (X-axis) with two display modes
    - **Mean value mode**: Aggregates across all age groups, colors cells by absolute mean rating
    - **Trend mode**: Computes linear regression slopes for each item×variety across age groups, colors by trend direction (red=Americanization, blue=Britishization)
    - **Sorting options**: Alphabetically, Average (default, ascending), Slope (only in trend mode)

### Changed/Fixed
- **Minor UI Fixes**: Better color distinction between Sweden and England, UMAP plot resizing behavior on small screens, reduced overall padding, count of participants in lexical selection tree and data overview

## [0.2.5] - 2026-08-20

### Changed/Fixed
- **Removed lru cache**: No significant speed up. Removed.
- **Isolated grammar callbacks to its own module**: Ran into deserialization problems when running the windows standalone version of the app. Should fix it.
- **Fixed column names**: Some functions used the wrong column names for some demographic variables.

## [0.2.4] - 2026-07-21

### Added
- **Standalone version**: Added pyinstaller-based scripts for standalone version of the dashboard plus Github actions for automated builds for Windows & Mac as well. Tested standalone version on Linux so far. 

## [0.2.3] - 2026-07-17

### Added
- **Use perceptual scale**: Added a switch to convert the data from ordinal responses to a psychometrically grounded perceptual scale.
- **Sorting options for item plots**: Added IQR and epsilon squared as sorting options for item plots.

### Changed/Fixed
- **Moved and fixed deselect non-twin items button**: Button now works as expected and deselects items, which are only present in the written section.
- **Added warnings when working with flagged items**: The dashboard now issues a warning to the user if flagged items are included in the analysis.
- **Added link to BSLVC database on Zenodo**
- **Added more normalization options for UMAP**

## [0.2.2] - 2026-06-17

### Added
- **Column-wise (item-wise) Z-score normalization**: Added a new "Z-Score (column / item-wise)" option (`zscore_col`) to the normalization dropdown. This standardizes each grammar item's ratings across all participants (column-wise) instead of standardizing each participant's ratings across all items (row-wise). It removes item-level mean differences and is particularly useful when group differences lie in relative item profiles rather than overall response levels. The option applies to UMAP computation and distance matrix export.
- **UMAP 4D**: Added option to compute 4 UMAP dimensions. These are visualized as linked scatter plots.

### Changed
- **Normalization dropdown option labels clarified**: The existing "Z-Score" option has been renamed to "Z-Score (row / participant-wise)" for clarity.


## [0.2.1] - 2026-06-11

### Changed
- **UMAP AI contour differentiation improved**: AI-generated varieties now render with stronger visual separation in UMAP, including a black dotted contour overlay and subtle point outlines to reduce blending with corresponding non-AI varieties.
- **About page citation version is now dynamic**: The "How to Cite" dashboard citation now reads the version from `version.py` instead of using a hardcoded value.
- **Cache invalidation hardened for production**: URL-based cache clearing is now disabled by default and gated behind `ENABLE_URL_CACHE_CLEAR`. Added a manual server command (`flask --app app clear-cache`) to clear disk cache, plot cache, and LRU caches in development workflows.
- **Lexical heatmap averages and hover refined**:
  - Axis labels now include summary means in parentheses, with lexical-item means balanced across varieties (equal variety weighting).

## [0.2.0] - 2026-06-05

### Changed
- **Variety type classification now uses database values first**: UMAP "Variety type" coloring and ENL/ESL/EFL batch selection now prefer `Variety_Type` from the database, with fallback handling for mapped labels.
- **Lexical heatmap variant metadata improved**: Axis labels and hover text now show both lexical variants from database metadata in `American - British` order.

### Fixed
- **Compare groups output schema mismatch**: Fixed a callback return-length bug when only one group (or no visible participants after filtering) was selected.
- **Regex warning in group detection**: Replaced regex-based variety detection with exact membership checks to avoid `str.contains` warning messages for labels containing regex characters.

## [0.1.9] - 2026-05-28

### Added
- **UMAP coordinates export in Advanced Actions**: Added an "Export UMAP Coordinates" button in the Data Export section (Participant Similarity mode) to export the exact coordinates currently passed to Plotly.
- **UMAP coordinate export log file**: UMAP coordinates are now exported as a ZIP that contains both the coordinate CSV and a log file with render settings and export metadata.

### Changed
- **Group comparison (Kruskal-Wallis ε²) now follows the imputed-data switch**: The Kruskal-Wallis ranking now uses raw or imputed data based on the current UI switch state and drops missing responses item-wise before each test.
- **Group comparison (Random Forest) remains imputed-only**: Random Forest training in group comparison continues to use imputed data because the classifier cannot handle missing values.
- **Method-aware importance label in comparison plot**: The secondary importance trace in the group comparison plot now uses a method-specific legend label (e.g., "Kruskal-Wallis ε²" vs. "RF importance") instead of always showing "RF importance".
- **UMAP coordinate export parsing**: Improved handling of Plotly typed-array payloads (especially for 3D UMAP) so exported CSV columns contain proper numeric `x`, `y`, and `z` values.
- **Hidden-point export semantics**: UMAP coordinate export explicitly includes all points, including legend-hidden traces and zero-opacity points, with dedicated visibility columns in the CSV.


## [0.1.8] - 2026-05-20

### Added
- **3D UMAP (experimental)**: New checkbox renders the UMAP embedding in three dimensions. Lasso selection is automatically hidden in 3D mode. DensMAP is automatically disabled in 3D mode.
- **UMAP quality metrics**: After each UMAP render, trustworthiness and continuity are displayed below the plot as colour-coded badges with tooltips. Metrics are computed using k = n_neighbours.
- **Variable ordering in group comparison**: Kruskal-Wallis ε² is now the default measure and implemented alongside RF Gini impurity
- **Slider for dens_lamdba**: Slider to control how strongly the density should be preserved in the dimensionality reduction.

### Changed
- **Variety classification from database**: All groupby operations in item plots and UMAP now use the `Variety_Type` column from the database instead of a hardcoded mapping, making the classification data-driven.
- **Advanced regional mapping**: The "Split England into regions (North/South)" button has been renamed to "Advanced regional mapping". The underlying CSV (`advanced_regional_mapping.csv`) now maps InformantID directly to a MainVariety replacement value; participants not listed keep their original variety unchanged.
- **Color stability**: Variety colors for unmapped varieties are now stable across app restarts (switched from Python's randomised `hash()` to MD5).
- **Existing colors**: Existing varieties have now more appropriate colors.
- **Library updates**: Updated to newer docker container with python 3.14.5. Updated all relevant python libraries.

### Fixed
- `KeyError: 'ids'` when clicking "Compare groups" after rendering a 3D UMAP.
- Fixed an error when pasting settings.
- UI fixes. 

## [0.1.7] - 2026-04-17

### Added
- **Support for AI data**
- **KDE contours in UMAP plot**

### Changed
- **Flagged items**: Added item M23 (item rendering was corrupted between collection years 2022-2026)

## [0.1.6] - 2026-02-17

### Added
- **Twin-item correlation plot**: Use spearman rank correlation on all twin-items
- **Download plot data**: Added a button for all item plots to download the data that was used for plotting
- **Random forest metrics in group comparison**: Added a tab with the random forest metrics when running a group comparison

### Changed

- **Correlation now with spearman rank correlation**: Switched correlations to spearman rank correlation.
- **UI**:
  - Changed the missingness quick selectors to 0, 1 & 2% (overall missingness is low)

- **DB**:
  - Changed imputation method to missForest with imputed values capped to integers.

- **Fix**:
  - Major varieties (e.g., England, Malta) are never conflated to "Other", even if only a few participants are selected.
  - Correlation matrix excludes missing values ('ND' values caused errors before).
  - Other minor fixes in the code.

## [0.1.5] - 2026-02-04

### Added
- **Export Aggregated Data Button**: New button in Advanced Actions (visible only in Item Ratings mode)
  - Exports aggregated data (average rating + CI, mode)

### Changed
- **UI**: 
  - Some smaller fixes and tweaks in the user interface
  - Renamed "problematic" to "flagged". See documentation on flagged items.
  - Modified data retrieval functions to return only normalized values for Gender, Qualifications and Languages
  - Hover info in plots now contain also the ungrouped main varieties (i.e. those that are grouped into "Other")

### Notes
- Requires DB Version 20260204

## [0.1.4] - 2026-01-13

### Added
- **Export Distance Matrix Button**: New button in Advanced Actions (visible only in Participant Similarity mode)
  - Exports pairwise distance matrix as CSV using the same settings as the UMAP plot
  - Uses selected distance metric (cosine/euclidean/manhattan), standardization, participants, and items
  - Participant IDs used as both row and column labels
- **Download Participant Metadata Button**: New button in Advanced Actions (visible in all analysis modes)
  - Downloads sociodemographic details for selected participants from database
  - Respects imputed/non-imputed data switch setting
  - Automatically removes sensitive columns (NameSchool, signature, CommentsTimeline)
- **Flexible Data Export Options**: Added two checkboxes in Data Export section for customizing export format
  - **Include sociodemographic data** (default: checked): Controls whether participant metadata columns are included
  - **Include item metadata** (default: unchecked): Controls whether to transpose data and add item metadata columns
  - Four export formats available:
    - Neither checked: Minimal format (InformantID + ratings only)
    - Only sociodemographic: Standard wide format (participants as rows, with metadata)
    - Only item metadata: Transposed format (items as rows, participants as columns, with item metadata)
    - Both checked: Transposed format with participant metadata as header rows
  - Filenames automatically indicate format type (minimal/wide/transposed)
- ** Items Table Download**: Added a download button for the grammar items

### Changed
- **Advanced Actions Restructuring**: Reorganized into two clear sections
  - **Data Export** section: All export/download buttons grouped together
  - **Settings** section: Copy/Paste and Save/Restore Settings grouped together
- **DB**: Updated database with new metadata for features.
- **UI Tweaks**: Minor ui tweaks

## [0.1.3] - 2025-11-28

### Changed
- **Regional mapping**: Added a switch in the interface instead of URL parameter
- **DB Version**: Now visible in footer
- **DB**: Added DB Version, added data for Balearic Islands, switched imputation from missForest to hdImpute
- **Citation**: Updated citation info

### Fixed
- **Regional mapping**: Switch was not working in production as paths for mapping CSV file were off in Docker file
- **Spain (Balearic Islands)**: Data point was not drawn on overview plot.

## [0.1.2] - 2025-11-18

### Added
- **About Page**: New dedicated About page with project information, citation information, technical details, and contact information
- **Auto-activate Plot View Tab**: Plot View tab now automatically activates when UMAP, Item, or RF plots finish rendering
- **Grammar item selection via Grammar Items table**: Users can now select grammar items in the grammar items table.
- **Regional mapping URL parameter**: URL parameter ?regional_mapping=true now activates the regional mapping of English participants to England_North and England_South
- **Added Documentation**

### Changed
- **License**: Changed from CC BY-SA 4.0 to MIT License for the dashboard software
  - Added MIT LICENSE file to repository
  - Updated footer to display MIT License with link
- **Grammar Items Preset Filtering**: 
  - Preset dropdown in table filter remains enabled when Item Difference mode is active
  - Mode-specific presets (Top 15, Mode: Spoken, Mode: Written) are now filtered out when Item Difference is enabled
- **Grammar Items Table Column Order**: Rearranged columns to: Item Code, Group, eWAVE, Item (more intuitive ordering)
- **Preset Dropdown Position**: Changed to open upward (`comboboxProps={"position": "top"}`) to prevent dropdown from being cut off
- **Getting Started Page**: Added a getting started section with a description of the grammar analysis module with three items (Basic Workflow, Case Study 1, Case Study 2)
- **Jump to Plot upon Finished Rendering**: The interface now automatically jumps to the plot tab, once rendering is finished.

### Removed
- **Superfluous Files**: Cleaned up unused project files:


## [0.1.1] - 2025-11-06

### Added
- **Version Number Display**: Added version number (v0.1.1) to the footer
- **Grammatical Items Table Enhancements**:
  - Added MultiSelect filter for presets (replacing item code filter)
  - Filter table by grammatical presets (e.g., "Top 15 spoken", "Mode: X", "Group: Y", "eWAVE: Z")
  - Added row selection functionality to the grammatical items table
  - "Select rows in tree" button to add selected table rows to the item selection tree
  - "Deselect rows in tree" button to remove selected table rows from the item selection tree
  - "Show only selected items" button to filter table based on tree selection
  - "Clear filters" button now also clears the quick search field
  - Helper text above grammar items tree directing users to the Grammatical Items tab
- **Tree Organization Improvements**:
  - Grammar items tree now organized by grammatical groups instead of section letters (A, B, C, etc.)
  - Maintained top-level distinction between "Spoken section" and "Written section"
  - Participants tree now sorted alphabetically by variety/country

### Changed
- **Grammar Items Table**:
  - Updated to show twin items when in pairs mode (item differences)
  - Items without twins are filtered out in pairs mode
  - Combined item codes displayed in format "A1 - G21" for pairs
  - Table filtering now uses rowData updates instead of AG Grid filterModel (more reliable)
- **Item Plots**:
  - Fixed x-axis range to -5 to 5 for item differences in "Mean (95% CI - split varieties)" mode
  - Previously used dynamic range which was inconsistent with other plot modes

### Fixed
- **AG Grid Compatibility**:
  - Filtering now works reliably

### Technical Details
- Modified `getMetaTable()` function to accept `preset_data` parameter
- Updated `drawGrammarItemsTree()` to organize by `group_finegrained` column
- Updated `drawParticipantsTree()` to sort varieties alphabetically
- Added new callbacks for preset-based filtering and table-tree integration
- Improved callback efficiency by using `prevent_initial_call='initial_duplicate'`

---

## [Previous Versions]

### [0.1.0] - 2024
- Initial release of BSLVC Dashboard
- UMAP visualization for participant similarity
- Grammar item analysis and plotting
- Interactive participant and item selection trees
- Preset management system
- Data export functionality
