from textwrap import dedent
import os
import json
import numpy as np
import pandas as pd
import plotly.graph_objs as go

from flask import send_file

import dash
from dash import dcc, html, dash_table
from dash.dependencies import Input, Output, State
import dash_player as player

# -------------------------
# CONFIG
# -------------------------

DEBUG = True

FRAMERATE_BY_FOOTAGE = {
    # new image-based inspection video (10 fps)
    "home_inspection_local": 10.0,

    # original demo / YouTube-backed datasets (24 fps)
    "james_bond": 24.0,
    "zebra": 24.0,
    "car_show_drone": 24.0,
    "car_footage": 24.0,
    "DroneCanalFestival": 24.0,
    "DroneCarFestival2": 24.0,
    "FarmDrone": 24.0,
    "ManCCTV": 24.0,
    "RestaurantHoldup": 24.0,
}

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

VIDEO_PATH = os.path.join(BASE_DIR, "assets", "home_inspection_video2.mp4")
INSPECTION_JSON_PATH = os.path.join(
    BASE_DIR, "inspection_data", "example2.json"
)

with open(INSPECTION_JSON_PATH, "r", encoding="utf-8") as f:
    inspection_data = json.load(f)

issues_list = inspection_data.get("detailedInspection", [])
executive_summary = inspection_data.get("executiveSummary", {})

issues_df = pd.DataFrame(issues_list)


# -------------------------
# DASH APP SETUP
# -------------------------

app = dash.Dash(__name__)
server = app.server

app.scripts.config.serve_locally = True
app.config["suppress_callback_exceptions"] = True


# -------------------------
# SERVE LOCAL VIDEO
# -------------------------

@server.route("/home_inspection_video2")
def serve_home_inspection_video2():
    return send_file(VIDEO_PATH, mimetype="video/mp4")


# -------------------------
# HELPER: LOAD OBJECT DETECTION CSVs
# -------------------------

def load_data(path):
    """
    Load data about a specific footage (given by the path).
    Returns:
      - dataframe with detections
      - padded class matrix info for heatmap
    """
    video_info_df = pd.read_csv(path)

    classes_list = video_info_df["class_str"].value_counts().index.tolist()
    n_classes = len(classes_list)

    root_round = np.ceil(np.sqrt(len(classes_list)))
    total_size = root_round ** 2
    padding_value = int(total_size - n_classes)
    classes_padded = np.pad(classes_list, (0, padding_value), mode="constant")

    classes_matrix = np.reshape(classes_padded, (int(root_round), int(root_round)))
    classes_matrix = np.flip(classes_matrix, axis=0)

    data_dict = {
        "video_info_df": video_info_df,
        "n_classes": n_classes,
        "classes_matrix": classes_matrix,
        "classes_padded": classes_padded,
        "root_round": root_round,
    }

    if DEBUG:
        print(f"{path} loaded.")

    return data_dict


# -------------------------
# HELPER: MARKDOWN POPUP
# -------------------------

def markdown_popup():
    return html.Div(
        id="markdown",
        className="model",
        style={"display": "none"},
        children=(
            html.Div(
                className="markdown-container",
                children=[
                    html.Div(
                        className="close-container",
                        children=html.Button(
                            "Close",
                            id="markdown_close",
                            n_clicks=0,
                            className="closeButton",
                            style={"border": "none", "height": "100%"},
                        ),
                    ),
                    html.Div(
                        className="markdown-text",
                        children=[
                            dcc.Markdown(
                                children=dedent(
                                    """
                                    ##### What am I looking at?
                                    
                                    This app enhances visualization of objects detected using state-of-the-art Mobile Vision Neural Networks.
                                    Most user generated videos are dynamic and fast-paced, which might be hard to interpret. A confidence
                                    heatmap stays consistent through the video and intuitively displays the model predictions. The pie chart
                                    lets you interpret how the object classes are divided, which is useful when analyzing videos with numerous
                                    and differing objects.
                                    """
                                )
                            )
                        ],
                    ),
                ],
            )
        ),
    )


# -------------------------
# MAIN LAYOUT
# -------------------------

app.layout = html.Div(
    children=[
        html.Div(
            id="top-bar",
            className="row",
            style={"backgroundColor": "#fa4f56", "height": "5px"},
        ),
        html.Div(
            className="container",
            children=[
                # LEFT SIDE
                html.Div(
                    id="left-side-column",
                    className="eight columns",
                    style={
                        "display": "flex",
                        "flexDirection": "column",
                        "flex": 1,
                        "height": "calc(100vh - 5px)",
                        "backgroundColor": "#F2F2F2",
                        "overflow-y": "scroll",
                        "marginLeft": "0px",
                        "justifyContent": "flex-start",
                        "alignItems": "center",
                    },
                    children=[
                        html.Div(
                            id="header-section",
                            children=[
                                html.H4("Object Detection Explorer"),
                                html.P(
                                    "To get started, select a footage you want to view, and choose the display "
                                    "mode (with or without bounding boxes). Then, you can start playing the video, "
                                    "and the visualization will be displayed depending on the current time."
                                ),
                                # html.Button(
                                #     "Learn More",
                                #     id="learn-more-button",
                                #     n_clicks=0,
                                # ),
                            ],
                        ),
                        # VIDEO PLAYER
                        html.Div(
                            className="video-outer-container",
                            children=html.Div(
                                style={
                                    "width": "100%",
                                    "paddingBottom": "56.25%",
                                    "position": "relative",
                                },
                                children=player.DashPlayer(
                                    id="video-display",
                                    style={
                                        "position": "absolute",
                                        "width": "100%",
                                        "height": "100%",
                                        "top": "0",
                                        "left": "0",
                                        "bottom": "0",
                                        "right": "0",
                                    },
                                    url="/home_inspection_video2",
                                    controls=True,
                                    playing=False,
                                    volume=1,
                                    width="100%",
                                    height="100%",
                                ),
                            ),
                        ),
                        # CONTROLS
                        html.Div(
                            className="control-section",
                            children=[
                                html.Div(
                                    className="control-element",
                                    children=[
                                        html.Div(
                                            children=["Minimum Confidence Threshold:"],
                                            style={"width": "40%"},
                                        ),
                                        html.Div(
                                            dcc.Slider(
                                                id="slider-minimum-confidence-threshold",
                                                min=20,
                                                max=80,
                                                marks={
                                                    i: f"{i}%"
                                                    for i in range(20, 81, 10)
                                                },
                                                value=30,
                                                updatemode="drag",
                                            ),
                                            style={"width": "60%"},
                                        ),
                                    ],
                                ),
                                html.Div(
                                    className="control-element",
                                    children=[
                                        html.Div(
                                            children=["Footage Selection:"],
                                            style={"width": "40%"},
                                        ),
                                        dcc.Dropdown(
                                            id="dropdown-footage-selection",
                                            options=[
                                                {
                                                    "label": "Home Inspection (Local)",
                                                    "value": "home_inspection_local",
                                                },
                                                {
                                                    "label": "Drone recording of a farm",
                                                    "value": "FarmDrone",
                                                },
                                                {
                                                    "label": "Restaurant Robbery",
                                                    "value": "RestaurantHoldup",
                                                },
                                            ],
                                            value="home_inspection_local",
                                            clearable=False,
                                            style={"width": "60%"},
                                        ),
                                    ],
                                ),
                                html.Div(
                                    className="control-element",
                                    children=[
                                        html.Div(
                                            children=["Video Display Mode:"],
                                            style={"width": "40%"},
                                        ),
                                        dcc.Dropdown(
                                            id="dropdown-video-display-mode",
                                            options=[
                                                {
                                                    "label": "Regular Display",
                                                    "value": "regular",
                                                },
                                                {
                                                    "label": "Display with Bounding Boxes",
                                                    "value": "bounding_box",
                                                },
                                            ],
                                            value="bounding_box",
                                            searchable=False,
                                            clearable=False,
                                            style={"width": "60%"},
                                        ),
                                    ],
                                ),
                                html.Div(
                                    className="control-element",
                                    children=[
                                        html.Div(
                                            children=["Graph View Mode:"],
                                            style={"width": "40%"},
                                        ),
                                        dcc.Dropdown(
                                            id="dropdown-graph-view-mode",
                                            options=[
                                                {
                                                    "label": "Visual Mode",
                                                    "value": "visual",
                                                },
                                                {
                                                    "label": "Detection Mode",
                                                    "value": "detection",
                                                },
                                            ],
                                            value="visual",
                                            searchable=False,
                                            clearable=False,
                                            style={"width": "60%"},
                                        ),
                                    ],
                                ),
                            ],
                        ),
                    ],
                ),
                # RIGHT SIDE
                html.Div(
                    id="right-side-column",
                    className="four columns",
                    style={
                        "height": "calc(100vh - 5px)",
                        "overflow-y": "scroll",
                        "marginLeft": "1%",
                        "display": "flex",
                        "backgroundColor": "#F9F9F9",
                        "flexDirection": "column",
                    },
                    children=[
                        # logo
                        html.Div(
                            className="img-container",
                            children=html.Img(
                                style={"height": "100%", "margin": "2px"},
                            ),
                        ),
                        # graphs
                        html.Div(id="div-visual-mode"),
                        html.Div(id="div-detection-mode"),
                        html.Div(style={"flex": "1"}),

                        # table + summary at the very bottom
                        html.Hr(),
                        html.H5("Inspection Issues (Home Inspection)"),
                        html.Div(id="issues-table-container"),
                        html.Div(id="executive-summary-container"),
                    ],
                ),

            ],
        ),
        markdown_popup(),
    ]
)


# -------------------------
# DATA LOADING FOR OBJECT DETECTION CSVs
# -------------------------

@app.server.before_first_request
def load_all_footage():
    global data_dict, url_dict

    data_dict = {
        "home_inspection_local": load_data(
            "data/home_inspection_object_data.csv"
        ),
        "james_bond": load_data("data/james_bond_object_data.csv"),
        "zebra": load_data("data/Zebra_object_data.csv"),
        "car_show_drone": load_data("data/CarShowDrone_object_data.csv"),
        "car_footage": load_data("data/CarFootage_object_data.csv"),
        "DroneCanalFestival": load_data(
            "data/DroneCanalFestivalDetectionData.csv"
        ),
        "DroneCarFestival2": load_data(
            "data/DroneCarFestival2DetectionData.csv"
        ),
        "FarmDrone": load_data("data/FarmDroneDetectionData.csv"),
        "ManCCTV": load_data("data/ManCCTVDetectionData.csv"),
        "RestaurantHoldup": load_data(
            "data/RestaurantHoldupDetectionData.csv"
        ),
    }

    url_dict = {
        "regular": {
            "FarmDrone": "https://youtu.be/aXfKuaP8v_A",
            "ManCCTV": "https://youtu.be/BYZORBIxgbc",
            "RestaurantHoldup": "https://youtu.be/WDin4qqgpac",
        },
        "bounding_box": {
            "FarmDrone": "https://youtu.be/pvvW5yZlpyc",
            "ManCCTV": "https://youtu.be/1oMrHLrtOZw",
            "RestaurantHoldup": "https://youtu.be/HOIKOwixYEY",
            "home_inspection_local": "/home_inspection_video2",
        },
    }


# -------------------------
# CALLBACKS
# -------------------------

# Footage selection -> switch between local and YouTube
@app.callback(
    Output("video-display", "url"),
    [Input("dropdown-footage-selection", "value"),
     Input("dropdown-video-display-mode", "value")],
)
def select_footage(footage, display_mode):
    if footage == "home_inspection_local":
        return "/home_inspection_video2"
    return url_dict[display_mode][footage]


# Learn more popup
# @app.callback(
#     Output("markdown", "style"),
#     [Input("learn-more-button", "n_clicks"),
#      Input("markdown_close", "n_clicks")],
# )
# def update_click_output(button_click, close_click):
#     if button_click > close_click:
#         return {"display": "block"}
#     else:
#         return {"display": "none"}


# Graph view mode -> visual
@app.callback(
    Output("div-visual-mode", "children"),
    [Input("dropdown-graph-view-mode", "value")],
)
def update_output(dropdown_value):
    if dropdown_value == "visual":
        return [
            dcc.Interval(
                id="interval-visual-mode",
                interval=700,
                n_intervals=0,
            ),
            html.Div(
                children=[
                    html.P(
                        children="Confidence Level of Object Presence",
                        className="plot-title",
                    ),
                    dcc.Graph(
                        id="heatmap-confidence",
                        style={"height": "45vh", "width": "100%"},
                    ),
                    html.P(
                        children="Object Count",
                        className="plot-title",
                    ),
                    dcc.Graph(
                        id="pie-object-count",
                        style={"height": "40vh", "width": "100%"},
                    ),
                ]
            ),
        ]
    else:
        return []


# Graph view mode -> detection
@app.callback(
    Output("div-detection-mode", "children"),
    [Input("dropdown-graph-view-mode", "value")],
)
def update_detection_mode(value):
    if value == "detection":
        return [
            dcc.Interval(
                id="interval-detection-mode",
                interval=700,
                n_intervals=0,
            ),
            html.Div(
                children=[
                    html.P(
                        children="Detection Score of Most Probable Objects",
                        className="plot-title",
                    ),
                    dcc.Graph(
                        id="bar-score-graph",
                        style={"height": "55vh"},
                    ),
                ]
            ),
        ]
    else:
        return []


# Bar graph
@app.callback(
    Output("bar-score-graph", "figure"),
    [Input("interval-detection-mode", "n_intervals")],
    [State("video-display", "currentTime"),
     State("dropdown-footage-selection", "value"),
     State("slider-minimum-confidence-threshold", "value")],
)
def update_score_bar(n, current_time, footage, threshold):
    layout = go.Layout(
        showlegend=False,
        paper_bgcolor="rgb(249,249,249)",
        plot_bgcolor="rgb(249,249,249)",
        xaxis={"automargin": True},
        yaxis={"title": "Score", "automargin": True, "range": [0, 1]},
    )

    if current_time is not None and footage in data_dict:
        fps = FRAMERATE_BY_FOOTAGE.get(footage, 24.0)
        current_frame = round(current_time * fps)

        if n > 0 and current_frame > 0:
            video_info_df = data_dict[footage]["video_info_df"]

            frame_df = video_info_df[video_info_df["frame"] == current_frame]
            threshold_dec = threshold / 100
            frame_df = frame_df[frame_df["score"] > threshold_dec]
            frame_df = frame_df[: min(8, frame_df.shape[0])]

            objects = frame_df["class_str"].tolist()
            object_count_dict = {x: 0 for x in set(objects)}
            objects_wc = []
            for obj in objects:
                object_count_dict[obj] += 1
                objects_wc.append(f"{obj} {object_count_dict[obj]}")

            colors = ["rgb(250,79,86)" for _ in range(len(objects_wc))]
            y_text = [
                f"{round(value * 100)}% confidence"
                for value in frame_df["score"].tolist()
            ]

            figure = go.Figure(
                {
                    "data": [
                        {
                            "hoverinfo": "x+text",
                            "name": "Detection Scores",
                            "text": y_text,
                            "type": "bar",
                            "x": objects_wc,
                            "marker": {"color": colors},
                            "y": frame_df["score"].tolist(),
                        }
                    ],
                    "layout": {
                        "showlegend": False,
                        "autosize": False,
                        "paper_bgcolor": "rgb(249,249,249)",
                        "plot_bgcolor": "rgb(249,249,249)",
                        "xaxis": {"automargin": True, "tickangle": -45},
                        "yaxis": {
                            "automargin": True,
                            "range": [0, 1],
                            "title": {"text": "Score"},
                        },
                    },
                }
            )
            return figure

    return go.Figure(data=[go.Bar()], layout=layout)


# Pie chart
@app.callback(
    Output("pie-object-count", "figure"),
    [Input("interval-visual-mode", "n_intervals")],
    [State("video-display", "currentTime"),
     State("dropdown-footage-selection", "value"),
     State("slider-minimum-confidence-threshold", "value")],
)
def update_object_count_pie(n, current_time, footage, threshold):
    layout = go.Layout(
        showlegend=True,
        paper_bgcolor="rgb(249,249,249)",
        plot_bgcolor="rgb(249,249,249)",
        autosize=False,
        margin=go.layout.Margin(l=10, r=10, t=15, b=15),
    )

    # Default empty figure
    empty_fig = go.Figure(data=[go.Pie()], layout=layout)

    # Basic guards
    if n is None or n == 0:
        return empty_fig
    if current_time is None or footage not in data_dict:
        return empty_fig

    fps = FRAMERATE_BY_FOOTAGE.get(footage, 24.0)
    current_frame = round(current_time * fps)

    if current_frame <= 0:
        return empty_fig

    # Now we are safe to use current_frame
    video_info_df = data_dict[footage]["video_info_df"]
    frame_df = video_info_df[video_info_df["frame"] == current_frame]

    threshold_dec = threshold / 100.0
    frame_df = frame_df[frame_df["score"] > threshold_dec]

    if frame_df.empty:
        return empty_fig

    class_counts = frame_df["class_str"].value_counts()
    classes = class_counts.index.tolist()
    counts = class_counts.tolist()
    text = [f"{count} detected" for count in counts]

    colorscale = [
        "#fa4f56",
        "#fe6767",
        "#ff7c79",
        "#ff908b",
        "#ffa39d",
        "#ffb6b0",
        "#ffc8c3",
        "#ffdbd7",
        "#ffedeb",
        "#ffffff",
    ]

    pie = go.Pie(
        labels=classes,
        values=counts,
        text=text,
        hoverinfo="text+percent",
        textinfo="label+percent",
        marker={"colors": colorscale[: len(classes)]},
    )
    return go.Figure(data=[pie], layout=layout)


# Heatmap
@app.callback(
    Output("heatmap-confidence", "figure"),
    [Input("interval-visual-mode", "n_intervals")],
    [State("video-display", "currentTime"),
     State("dropdown-footage-selection", "value"),
     State("slider-minimum-confidence-threshold", "value")],
)
def update_heatmap_confidence(n, current_time, footage, threshold):
    layout = go.Layout(
        showlegend=False,
        paper_bgcolor="rgb(249,249,249)",
        plot_bgcolor="rgb(249,249,249)",
        autosize=False,
        margin=go.layout.Margin(l=10, r=10, b=20, t=20, pad=4),
    )

    # Default empty heatmap (or empty-like figure)
    empty_fig = go.Figure(data=[go.Heatmap(z=[[0]])], layout=layout)

    if n is None or n == 0:
        return empty_fig
    if current_time is None or footage not in data_dict:
        return empty_fig

    fps = FRAMERATE_BY_FOOTAGE.get(footage, 24.0)
    current_frame = round(current_time * fps)

    if current_frame <= 0:
        return empty_fig

    # Safe to use current_frame now
    video_info_df = data_dict[footage]["video_info_df"]
    classes_padded = data_dict[footage]["classes_padded"]
    root_round = data_dict[footage]["root_round"]
    classes_matrix = data_dict[footage]["classes_matrix"]

    frame_df = video_info_df[video_info_df["frame"] == current_frame]

    threshold_dec = threshold / 100.0
    frame_df = frame_df[frame_df["score"] > threshold_dec]

    frame_no_dup = frame_df[["class_str", "score"]].drop_duplicates(
        "class_str"
    )
    frame_no_dup.set_index("class_str", inplace=True)

    score_list = []
    for el in classes_padded:
        if el in frame_no_dup.index.values:
            score_list.append(frame_no_dup.loc[el][0])
        else:
            score_list.append(0)

    score_matrix = np.reshape(score_list, (-1, int(root_round)))
    score_matrix = np.flip(score_matrix, axis=0)

    if frame_no_dup.shape != (0, 1):
        colorscale = [[0, "#f9f9f9"], [1, "#fa4f56"]]
    else:
        colorscale = [[0, "#f9f9f9"], [1, "#f9f9f9"]]

    hover_text = [
        f"{score * 100:.2f}% confidence" for score in score_list
    ]
    hover_text = np.reshape(hover_text, (-1, int(root_round)))
    hover_text = np.flip(hover_text, axis=0)

    classes_matrix = classes_matrix.astype(dtype="|U40")
    for index, row in enumerate(classes_matrix):
        row = list(map(lambda x: "<br>".join(x.split()), row))
        classes_matrix[index] = row

    annotation = []
    for y_cord in range(int(root_round)):
        for x_cord in range(int(root_round)):
            annotation_dict = dict(
                showarrow=False,
                text=classes_matrix[y_cord][x_cord],
                xref="x",
                yref="y",
                x=x_cord,
                y=y_cord,
            )
            if score_matrix[y_cord][x_cord] > 0:
                annotation_dict["font"] = {
                    "color": "#F9F9F9",
                    "size": "11",
                }
            else:
                annotation_dict["font"] = {
                    "color": "#606060",
                    "size": "11",
                }
            annotation.append(annotation_dict)

    figure = {
        "data": [
            {
                "colorscale": colorscale,
                "showscale": False,
                "hoverinfo": "text",
                "text": hover_text,
                "type": "heatmap",
                "zmin": 0,
                "zmax": 1,
                "xgap": 1,
                "ygap": 1,
                "z": score_matrix,
            }
        ],
        "layout": {
            "showlegend": False,
            "autosize": False,
            "paper_bgcolor": "rgb(249,249,249)",
            "plot_bgcolor": "rgb(249,249,249)",
            "margin": {"l": 10, "r": 10, "b": 20, "t": 20, "pad": 2},
            "annotations": annotation,
            "xaxis": {
                "showticklabels": False,
                "showgrid": False,
                "side": "top",
                "ticks": "",
            },
            "yaxis": {
                "showticklabels": False,
                "showgrid": False,
                "side": "left",
                "ticks": "",
            },
        },
    }

    return figure


# -------------------------
# ISSUES TABLE + EXEC SUMMARY (populate at end of video)
# -------------------------

@app.callback(
    [Output("issues-table-container", "children"),
     Output("executive-summary-container", "children")],
    Input("video-display", "currentTime"),
    State("video-display", "duration"),
    State("dropdown-footage-selection", "value"),
)
def show_issues_at_end(current_time, duration, footage):
    if footage != "home_inspection_local":
        return (
            html.P("Select 'Home Inspection (Local)' and play the video to see the inspection summary."),
            html.Div()
        )

    if current_time is None or duration is None:
        return (
            html.P("Play the video to see the inspection summary when it finishes."),
            html.Div()
        )

    # Wait until near the end (1s tolerance)
    if current_time < duration - 1:
        return (
            html.P("Inspection issues and summary will appear once the video has finished playing."),
            html.Div()
        )

    # --- Issues table from JSON ---
    if issues_df.empty:
        issues_table = html.P("No issues found in inspection report.")
    else:
        df_display = issues_df.copy()
        df_display["issuesFound"] = df_display["issuesFound"].apply(
            lambda x: "; ".join(x) if isinstance(x, list) else x
        )

        columns = [
            {"name": "Area", "id": "area"},
            {"name": "Condition", "id": "condition"},
            {"name": "Compliance", "id": "complianceStatus"},
            {"name": "Issues Found", "id": "issuesFound"},
            {"name": "Recommendation", "id": "recommendation"},
        ]

        issues_table = dash_table.DataTable(
            id="issues-table",
            columns=columns,
            data=df_display[[c["id"] for c in columns]].to_dict("records"),
            style_table={"maxHeight": "45vh", "overflowY": "auto"},
            style_cell={
                "whiteSpace": "normal",
                "height": "auto",
                "fontSize": 12,
            },
            style_data_conditional=[
                {
                    "if": {"filter_query": "{complianceStatus} = 'Non-compliant'"},
                    "backgroundColor": "#ffe6e6",
                    "color": "#a80000",
                }
            ],
            page_size=20,
        )

    # --- Executive summary from JSON ---
    if not executive_summary:
        summary_block = html.P("No executive summary available in inspection report.")
    else:
        summary_block = html.Div(
            [
                html.H6("Executive Summary"),
                html.P(
                    f"Overall condition: "
                    f"{executive_summary.get('overallCondition', 'N/A')}"
                ),
                html.P("Critical issues:"),
                html.Ul([
                    html.Li(item)
                    for item in executive_summary.get("criticalIssues", [])
                ]),
                html.P("Recommended actions:"),
                html.Ul([
                    html.Li(item)
                    for item in executive_summary.get("recommendedActions", [])
                ]),
            ]
        )

    return issues_table, summary_block


# -------------------------
# RUN SERVER
# -------------------------

if __name__ == "__main__":
    app.run(debug=DEBUG, dev_tools_hot_reload=False)
