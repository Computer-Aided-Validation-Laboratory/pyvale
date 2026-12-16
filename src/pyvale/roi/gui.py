# ================================================================================
# pyvale: the python validation engine
# License: MIT
# Copyright (C) 2025 The Computer Aided Validation Team
# ================================================================================

try:
    from pyqtgraph.Qt import QtWidgets, QtCore, QtGui
    import pyqtgraph as pg
except (ImportError, OSError):
    QtWidgets = None
    QtCore = None
    QtGui = None
    pg = None
import cv2
import numpy as np
import matplotlib.pyplot as plt
import math
import yaml
import os
from dataclasses import dataclass
from pathlib import Path
from functools import partial
from pyvale.roi.roi import load_roi_yaml, roi_definition_from_entries


def _require_gui_dependencies() -> None:
    if pg is None or QtWidgets is None or QtCore is None or QtGui is None:
        raise ImportError(
            "RegionOfInterest interactive GUI features require pyqtgraph "
            "and a working Qt runtime. Install the missing Qt system "
            "libraries or use read_yaml, read_array, rect_boundary, or "
            "rect_region for non-interactive ROI setup."
        )


class _RoiViewBox(pg.ViewBox if pg is not None else object):
    """ViewBox with middle-drag panning and shape drag gestures."""

    def __init__(self, editor):
        super().__init__(enableMenu=False)
        self.editor = editor

    def mouseDragEvent(self, event, axis=None):
        if event.button() == QtCore.Qt.MouseButton.MiddleButton:
            if not event.isFinish():
                previous_point = self.mapToView(event.lastPos())
                current_point = self.mapToView(event.pos())
                self.translateBy(
                    x=previous_point.x() - current_point.x(),
                    y=previous_point.y() - current_point.y(),
                )
            event.accept()
            return

        if (
            event.button() == QtCore.Qt.MouseButton.LeftButton
            and self.editor._active_drag_shape() is not None
        ):
            self.editor._handle_shape_drag(event, self)
            return

        super().mouseDragEvent(event, axis=axis)


@dataclass(slots=True)
class _RoiEditorState:
    roi_entries: list[dict[str, object]]
    seed_entries: list[dict[str, object]]
    subset_size: int


class RegionOfInterest:
    """
    A class for interactively selecting and manipulating ROI of an image before passing to the DIC engine. 

    Users can:
    - Interactively select rectangular, circular, or polygonal regions on the image.
    - Add or subtract selected regions from the mask.
    - Undo and reset the mask changes.
    - read in previously created ROIs 
    - save created ROI as text or binary file.
    - Display/save the ROI overlayed over the reference.
    - Programatically select a rectangular ROI for consistency.
    
    Public attributes:
        image (np.ndarray): The image on which regions of interest are selected.
        mask (np.ndarray): A binary mask representing the selected regions of interest.
    """
    
    def __init__(
        self,
        ref_image: str | np.ndarray | Path,
        *,
        require_seed: bool = True,
    ):
        """
        Parameters
        ----------
        ref_image : str, numpy.ndarray, pathlib.Path
            location of the reference image.
        
        Raises
        ------
            ValueError: If the image cannot be loaded or is invalid.
        """
        if isinstance(ref_image, str):
            self.ref_image = cv2.imread(ref_image)
        elif isinstance(ref_image, Path):
            self.ref_image = cv2.imread(str(ref_image))
        else:
            self.ref_image = ref_image.copy()

        if self.ref_image is None:
            raise ValueError("Invalid image input")

        self.require_seed = require_seed
        self.mask = np.zeros(self.ref_image.shape[:2], dtype=bool)
        self.seed = []
        self.seed_rois = []
        self.seed_roi = None
        self.__roi_selected = False
        self.roi_list = []
        self.add_list = []
        self._undo_history: list[_RoiEditorState] = []
        self._redo_history: list[_RoiEditorState] = []
        self._history_state: _RoiEditorState | None = None
        
        # Drawing states
        self.drawing_modes = {
            'seed': False,
            'rect': False,
            'circle': False,
            'poly': False
        }
        self.removing_modes = {
            'rect': False,
            'circle': False,
            'poly': False
        }
        
        # GUI elements (initialized in interactive_selection)
        self.main_view = None
        self.fill_layer = None
        self.buttons = {}
        self.poly_points = []
        self._drag_roi = None
        self._drag_shape = None
        self._drag_is_adding = True
        self._drag_start = None
        self.fill_array = None
        self.temp_mask = None

        self.height = None
        self.width = None
        self.subset_size = 21
        self.coord_label = None
        self.status_label = None
        self.seed_input = None

    def interactive_selection(self):
        """
        Interactive GUI to select a region of interest (ROI) in the image using openCV.
        """
        _require_gui_dependencies()
        self.__roi_selected = True
        
        # Initialize GUI
        fill_array, temp_mask = self._setup_gui()
        self._connect_signals(fill_array, temp_mask)
        
        # Show and run
        self.main_window.show()
        pg.exec()
        
        # Process seed
        self._finalize_seed_selection()

        # finalize mask
        self.mask = temp_mask

    def _setup_gui(self) -> tuple[np.ndarray, np.ndarray]:
        """Setup the main GUI window and sidebar."""
        _require_gui_dependencies()
        app = pg.mkQApp("ROI GUI")
        self.main_window = CustomMainWindow(dic_obj=self)
        self.main_window.setWindowTitle("PyVale · Region of Interest")
        self.main_window.setMinimumSize(980, 640)
        self.main_window.setStyleSheet("""
            QWidget { background: #666666; color: #ffffff; font-size: 13px; }
            QPushButton {
                background: #f7f8f4; color: #20231e; border: 1px solid #d4d6cf;
                border-radius: 7px; padding: 9px 11px; text-align: left;
                font-weight: 600;
            }
            QPushButton:hover { background: #c4ed8e; border-color: #c4ed8e; }
            QPushButton:pressed { background: #a9d56f; }
            QPushButton:disabled { color: #a6a6a6; background: #ddddda; }
            QLineEdit { background: #f7f8f4; color: #20231e; border: 1px solid #d4d6cf; border-radius: 5px; padding: 5px; }
            QLabel { background: transparent; }
        """)
        main_layout = QtWidgets.QHBoxLayout()
        self.main_window.setLayout(main_layout)
        self.main_window.resize(1280, 820)

        """Setup the graphics view and image display."""
        self.graphics_widget = pg.GraphicsLayoutWidget()
        self.main_view = _RoiViewBox(self)
        self.main_view.setAspectLocked(True)
        self.graphics_widget.addItem(self.main_view, row=0, col=0)

        # Setup image
        rotated = np.rot90(self.ref_image, k=1)
        rotated = np.flip(rotated,axis=0)
        img = pg.ImageItem(rotated)
        self.main_view.addItem(img)
        self.main_view.disableAutoRange('xy')
        self.main_view.autoRange()
        self.main_view.invertY(True)

        # Setup fill layer
        self.fill_layer = pg.ImageItem()
        self.fill_layer.setZValue(1)
        self.main_view.addItem(self.fill_layer)
        self.height, self.width = self.ref_image.shape[:2]

        # these are flipped because of the way pyqtgraph works
        fill_array = np.zeros((self.height, self.width, 4), dtype=np.uint8)
        temp_mask = np.zeros((self.height, self.width), dtype=bool)

        # Setup drawing overlays
        self._setup_drawing_overlays()


        # Create sidebar
        sidebar = self._create_sidebar(fill_array, temp_mask)
        sidebar_widget = QtWidgets.QWidget()
        sidebar_widget.setLayout(sidebar)
        sidebar_widget.setFixedWidth(300)
        sidebar_widget.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Fixed,
            QtWidgets.QSizePolicy.Policy.Expanding
        )
        self.graphics_widget.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Expanding
        )
        
        # Create graphics widget
        main_layout.addWidget(self.graphics_widget, stretch=1)
        main_layout.addWidget(sidebar_widget)

        return fill_array, temp_mask

    def _create_sidebar(self, fill_array, temp_mask):
        """Create the sidebar with all buttons."""
        sidebar = QtWidgets.QVBoxLayout()
        
        # Helper function for styled titles
        def make_title(text):
            label = QtWidgets.QLabel(text)
            label.setStyleSheet("font-weight: 700; color: #c4ed8e; font-size: 11px; letter-spacing: 1px; margin-top: 8px; margin-bottom: 2px;")
            return label

        # Create all buttons
        button_configs = [
            ("FILE ACTIONS", [("open_roi", "Open ROI..."),
                              ("save_roi", "Save Current ROI...")]),

            ("EDIT REGION", [("add_rect", "Rectangle"),
                             ("add_circle", "Circle / Ellipse"),
                             ("add_poly", "Polygon")]),
        ]
        if self.require_seed:
            button_configs.append(("SEED LOCATION", "SEED_SECTION"))
        button_configs.extend([
            ("UNDO / REDO", [("undo_prev", "Undo"),
                             ("redo_prev", "Redo")]),

            ("COMPLETION", [("finished", "ROI Completed")])
        ])

        self.buttons = {}
        for section_title, button_list in button_configs:
            sidebar.addWidget(make_title(section_title))

            if section_title == "EDIT REGION":
                self.operation_combo = QtWidgets.QComboBox()
                self.operation_combo.addItems(["Add to region", "Cut from region"])
                self.operation_combo.setStyleSheet(
                    "QComboBox { background: #f7f8f4; color: #20231e; "
                    "border: 1px solid #c4ed8e; border-radius: 6px; padding: 7px; }"
                )
                sidebar.addWidget(self.operation_combo)

            if button_list == "SEED_SECTION":

                # Seed size input layout
                seed_layout = QtWidgets.QHBoxLayout()

                seed_label = QtWidgets.QLabel("Seed Size (odd):")
                seed_input = QtWidgets.QLineEdit()
                seed_input.setFixedWidth(60)
                seed_input.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
                
                # Default subset size
                seed_input.setText(str(self.subset_size))

                # Restrict to integer input
                validator = QtGui.QIntValidator(1, 999)
                seed_input.setValidator(validator)

                # Enforce odd values
                def enforce_odd():
                    text = seed_input.text()
                    if text.isdigit():
                        val = int(text)
                        if val % 2 == 0:  # Convert even → odd
                            val += 1
                            seed_input.setText(str(val))
                        
                        self.subset_size = val
                        if self.seed_rois:
                            centers = []
                            for seed_roi in self.seed_rois:
                                try:
                                    old_rect = seed_roi.pos()
                                    old_size = seed_roi.size()
                                except RuntimeError:
                                    continue
                                centers.append(QtCore.QPointF(old_rect.x() + old_size.x() / 2,
                                                              old_rect.y() + old_size.y() / 2))
                                self._remove_graphics_item(seed_roi)

                            self.seed_rois = []
                            self.seed_roi = None
                            for center in centers:
                                self._draw_seed_roi(center, fill_array, temp_mask)
                        self._record_history()

                seed_input.editingFinished.connect(enforce_odd)

                seed_layout.addWidget(seed_label)
                seed_layout.addWidget(seed_input)
                sidebar.addLayout(seed_layout)

                self.seed_input = seed_input

                # Add Seed Button
                btn = QtWidgets.QPushButton("Add Reliability Guided Seed Location")
                self.buttons["add_seed"] = btn
                sidebar.addWidget(btn)

                sidebar.addSpacing(8)
                continue

            for btn_id, btn_text in button_list:
                btn = QtWidgets.QPushButton(btn_text)
                self.buttons[btn_id] = btn
                sidebar.addWidget(btn)

            sidebar.addSpacing(8)

        # Initial button states
        self.buttons['undo_prev'].setEnabled(False)
        self.buttons['redo_prev'].setEnabled(False)

        # Coordinate display label
        self.coord_label = QtWidgets.QLabel("(-, -)")
        self.coord_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight)

        self.coord_label.setMinimumWidth(120)
        self.coord_label.setMaximumWidth(280)

        self.coord_label.setStyleSheet("""
            QLabel {
                background-color: #555555;
                color: #c4ed8e;
                padding: 7px;
                border-radius: 5px;
                font-family: monospace;
                font-size: 12px;
            }
        """)

        self.status_label = QtWidgets.QLabel(
            "Choose a tool. Middle-drag to pan; use the wheel to zoom.\n"
            "Right-click to finish a polygon."
        )
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("color: #ffffff; padding: 8px; background: #555555; border-left: 3px solid #c4ed8e; border-radius: 5px;")
        self.buttons["finished"].setStyleSheet(
            "QPushButton { background: #c4ed8e; color: #20231e; "
            "border: 1px solid #c4ed8e; border-radius: 7px; padding: 10px; "
            "font-weight: 700; } QPushButton:hover { background: #d5f5ad; }"
        )
        sidebar.addWidget(self.status_label)
        sidebar.addStretch()
        sidebar.addWidget(self.coord_label)

        self._history_state = self._capture_editor_state()

        return sidebar


    def _setup_drawing_overlays(self):
        """Setup scatter plots and lines for polygon drawing."""
        self.add_scatter = pg.ScatterPlotItem(size=10, pen=pg.mkPen(None), brush=pg.mkBrush('b'))
        self.sub_scatter = pg.ScatterPlotItem(size=10, pen=pg.mkPen(None), brush=pg.mkBrush('r'))
        self.add_line = pg.PlotDataItem(pen=pg.mkPen('b', width=3))
        self.sub_line = pg.PlotDataItem(pen=pg.mkPen('r', width=3))
        
        for item in [self.add_scatter, self.sub_scatter, self.add_line, self.sub_line]:
            self.main_view.addItem(item)

    def _connect_signals(self, fill_array: np.ndarray, temp_mask: np.ndarray):
        """Connect all button signals to their handlers."""
        self.fill_array = fill_array
        self.temp_mask = temp_mask
        signal_map = {
            'add_rect': lambda: self._start_shape_mode('rect'),
            'add_circle': lambda: self._start_shape_mode('circle'),
            'add_poly': lambda: self._start_shape_mode('poly'),
            'undo_prev': lambda: self._undo_last(fill_array, temp_mask),
            'redo_prev': lambda: self._redo_last(fill_array, temp_mask),
            'save_roi': lambda: self._save_interactive_roi(),
            'open_roi': lambda: self._open_interactive_roi(fill_array, temp_mask),
            'finished': self._finish
        }
        if 'add_seed' in self.buttons:
            signal_map['add_seed'] = lambda: self._start_drawing_mode('seed')

        for btn_id, handler in signal_map.items():
            self.buttons[btn_id].clicked.connect(handler)

        self.main_view.scene().sigMouseClicked.connect(partial(self._mouse_clicked, fill_array=fill_array, temp_mask=temp_mask))
        self.main_view.scene().sigMouseMoved.connect(self._mouse_moved)

    def _start_shape_mode(self, shape: str) -> None:
        """Start a shape tool using the selected add/cut operation."""
        if self.operation_combo.currentIndex() == 0:
            self._start_drawing_mode(shape)
        else:
            self._start_removing_mode(shape)


    def _mouse_moved(self, pos):
        """Handle mouse movement to update coordinate display."""
        if self.main_view.sceneBoundingRect().contains(pos):
            mouse_point = self.main_view.mapSceneToView(pos)
            # Convert from graphics coordinates to image coordinates
            img_x = int(math.floor(mouse_point.x()))
            img_y = int(math.floor(self.height - mouse_point.y()))
            
            # Clamp coordinates to image bounds
            img_x = max(0, min(img_x, self.width - 1))
            img_y = max(0, min(img_y, self.height - 1))
            
            self.coord_label.setText(f"({img_x}, {self.height-img_y-1})")
        else:
            self.coord_label.setText("(-, -)")

    def _start_drawing_mode(self, mode):
        """Start drawing mode for specified shape type."""
        self._reset_all_modes()
        self.drawing_modes[mode] = True
        self._set_shape_interaction(False)
        self.main_view.setCursor(QtCore.Qt.CursorShape.CrossCursor)
        
        if mode == 'poly':
            self.poly_points = []
            self.add_scatter.setData([], [])
            self.add_line.setData([], [])
            self.status_label.setText("Click to place polygon points. Right-click to finish.")
        elif mode == 'seed':
            self.buttons['add_seed'].setEnabled(False)
            self.status_label.setText("Click the image to place the solver seed.")
        elif mode in {'rect', 'circle'}:
            if mode == 'rect':
                draw_instruction = "Drag between opposite corners to draw a rectangle."
            else:
                draw_instruction = "Click the centre, then drag to set the circle radius."
            self.status_label.setText(f"{draw_instruction} Middle-drag to pan.")
        else:
            self.status_label.setText(f"Click the image to place a {mode}.")

    def _start_removing_mode(self, mode):
        """Start removing mode for specified shape type."""
        self._reset_all_modes()
        self.removing_modes[mode] = True
        self._set_shape_interaction(False)
        self.main_view.setCursor(QtCore.Qt.CursorShape.CrossCursor)
        
        if mode == 'poly':
            self.poly_points = []
            self.sub_scatter.setData([], [])
            self.sub_line.setData([], [])
            self.status_label.setText("Click to place polygon points. Right-click to finish.")
        elif mode in {'rect', 'circle'}:
            if mode == 'rect':
                cut_instruction = "Drag between corners to cut a rectangle."
            else:
                cut_instruction = "Click the centre, then drag to set the cut radius."
            self.status_label.setText(f"{cut_instruction} Middle-drag to pan.")
        else:
            self.status_label.setText(f"Click the image to place a {mode} to remove.")

    def _reset_all_modes(self):
        """Reset all drawing and removing modes."""
        for mode in self.drawing_modes:
            self.drawing_modes[mode] = False
        for mode in self.removing_modes:
            self.removing_modes[mode] = False

    def _finish_mode(self):
        """Finish current drawing/removing mode."""
        self._reset_all_modes()
        self._set_shape_interaction(True)
        self.main_view.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        if 'add_seed' in self.buttons:
            self.buttons['add_seed'].setEnabled(True)
        if self.status_label is not None:
            self.status_label.setText("Ready. Choose a tool to edit the ROI.")

    def _mouse_clicked(self, event, fill_array: np.ndarray, temp_mask: np.ndarray) -> None:
        """Handle mouse clicks for drawing shapes."""
        if self.drawing_modes['poly'] or self.removing_modes['poly']:
            self._handle_polygon_click(event, fill_array, temp_mask)
        elif self.drawing_modes['seed']:
            self._handle_seed_click(event, fill_array, temp_mask)

    def _active_drag_shape(self) -> tuple[str, bool] | None:
        """Return the active rectangle or circle tool and its operation."""
        for shape in ("rect", "circle"):
            if self.drawing_modes[shape]:
                return shape, True
            if self.removing_modes[shape]:
                return shape, False
        return None

    def _set_shape_interaction(self, enabled: bool) -> None:
        """Keep existing shapes from intercepting drawing gestures."""
        accepted_buttons = (
            QtCore.Qt.MouseButton.LeftButton
            if enabled
            else QtCore.Qt.MouseButton.NoButton
        )
        for item in [*self.roi_list, *self.seed_rois]:
            item.setAcceptedMouseButtons(accepted_buttons)
            for handle in item.getHandles():
                handle.setAcceptedMouseButtons(accepted_buttons)

    def _handle_shape_drag(self, event, view_box) -> None:
        """Create a rectangle or circle from a left-button drag."""
        active_tool = self._active_drag_shape()
        if active_tool is None:
            return

        if event.isStart():
            self._drag_shape, self._drag_is_adding = active_tool
            self._drag_start = view_box.mapToView(event.buttonDownPos())
            self._drag_roi = self._create_shape_roi(
                self._drag_shape,
                self._drag_start,
                self._drag_is_adding,
            )
            self._drag_roi.setAcceptedMouseButtons(QtCore.Qt.MouseButton.NoButton)
            for handle in self._drag_roi.getHandles():
                handle.setAcceptedMouseButtons(QtCore.Qt.MouseButton.NoButton)
            self.main_view.addItem(self._drag_roi)

        if self._drag_roi is not None:
            self._resize_drag_shape(view_box.mapToView(event.pos()))

        if event.isFinish():
            if self._drag_roi is not None:
                roi_data = self._get_roi_data(
                    self._drag_roi,
                    self._drag_is_adding,
                )
                self._remove_graphics_item(self._drag_roi)
                roi = self._create_roi_from_data(roi_data)
                self._add_roi_to_scene(
                    roi,
                    self._drag_is_adding,
                    self.fill_array,
                    self.temp_mask,
                )
            self._drag_roi = None
            self._drag_shape = None
            self._drag_start = None
            self._finish_mode()
        event.accept()

    def _resize_drag_shape(self, end_point) -> None:
        """Update the live shape preview from the current drag point."""
        start_point = self._drag_start
        if self._drag_shape == "rect":
            left = min(start_point.x(), end_point.x())
            top = min(start_point.y(), end_point.y())
            width = max(abs(end_point.x() - start_point.x()), 1.0)
            height = max(abs(end_point.y() - start_point.y()), 1.0)
        else:
            radius = math.hypot(
                end_point.x() - start_point.x(),
                end_point.y() - start_point.y(),
            )
            left = start_point.x() - radius
            top = start_point.y() - radius
            width = max(2.0 * radius, 1.0)
            height = width

        self._drag_roi.setPos([left, top])
        self._drag_roi.setSize([width, height], finish=False)

    def _handle_polygon_click(self, event, fill_array: np.ndarray, temp_mask: np.ndarray):
        """Handle polygon drawing clicks."""
        is_adding = self.drawing_modes['poly']
        scatter = self.add_scatter if is_adding else self.sub_scatter
        line = self.add_line if is_adding else self.sub_line
        
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            pos = event.scenePos()
            if self.main_view.sceneBoundingRect().contains(pos):
                mouse_point = self.main_view.mapSceneToView(pos)
                self.poly_points.append([mouse_point.x(), mouse_point.y()])
                scatter.setData([p[0] for p in self.poly_points], [p[1] for p in self.poly_points])
                if len(self.poly_points) > 1:
                    line.setData([p[0] for p in self.poly_points], [p[1] for p in self.poly_points])
                    
        elif event.button() == QtCore.Qt.MouseButton.RightButton:
            self._finish_polygon_drawing(is_adding, fill_array, temp_mask)


    def _draw_seed_roi(self, center_pos, fill_array, temp_mask):
        """Draw a seed ROI with current subset_size."""
        if center_pos is None:
            return

        x = math.floor(center_pos.x() - self.subset_size / 2)
        y = math.floor(center_pos.y() - self.subset_size / 2)
        seed_roi = self._create_seed_roi(
            [x, y],
            [self.subset_size, self.subset_size],
            fill_array,
            temp_mask,
        )
        self.seed_rois.append(seed_roi)
        self.seed_roi = seed_roi
        self._redraw_fill_layer(fill_array, temp_mask)

    def _create_seed_roi(self, position, size, fill_array, temp_mask):
        """Create a non-resizable seed marker and attach its preview update."""
        seed_roi = pg.RectROI(
            position, size,
            pen=pg.mkPen('y', width=3),
            hoverPen=pg.mkPen('b', width=3),
            handlePen='#0000',
            handleHoverPen='#0000'
        )

        # Remove all handles to make it non-interactive
        for handle in seed_roi.getHandles():
            seed_roi.removeHandle(handle)

        self.main_view.addItem(seed_roi)
        seed_roi.sigRegionChanged.connect(lambda: self._redraw_fill_layer(fill_array, temp_mask))
        return seed_roi

    def _handle_seed_click(self, event, fill_array, temp_mask):
        """Handle seed location clicks."""

        if event.button() != QtCore.Qt.MouseButton.LeftButton:
            return

        pos = event.scenePos()
        start_point = self.main_view.mapSceneToView(pos)

        self._draw_seed_roi(start_point, fill_array, temp_mask)
        self._record_history()
        self._finish_mode()

    def _handle_shape_click(self, event, fill_array, temp_mask):
        """Handle rectangle and circle drawing clicks."""
        if event.button() != QtCore.Qt.MouseButton.LeftButton:
            return

        pos = event.scenePos()
        start_point = self.main_view.mapSceneToView(pos)
        
        # Determine shape type and add/remove mode
        shape_type = None
        is_adding = True
        
        for mode in ['rect', 'circle']:
            if self.drawing_modes[mode]:
                shape_type = mode
                is_adding = True
                break
            elif self.removing_modes[mode]:
                shape_type = mode
                is_adding = False
                break

        if shape_type:
            roi = self._create_shape_roi(shape_type, start_point, is_adding)
            self._add_roi_to_scene(roi, is_adding, fill_array, temp_mask)
            self._finish_mode()

    def _create_shape_roi(self, shape_type, start_point, is_adding):
        """Create ROI object for rectangle or circle."""
        pen = pg.mkPen('g', width=4) if is_adding else pg.mkPen('r', width=4)
        hover_pen = pg.mkPen('b', width=4)
        handle_pen = pg.mkPen('b', width=4)
        
        if shape_type == 'rect':
            roi = pg.RectROI(
                start_point, [self.width/6, self.height/6],
                pen=pen, hoverPen=hover_pen, handlePen=handle_pen, handleHoverPen=hover_pen
            )
            roi.addScaleHandle([1, 0], [0.0, 1.0])
            roi.addScaleHandle([0, 1], [1.0, 0.0])
            roi.addScaleHandle([0, 0], [1.0, 1.0])
            roi.addTranslateHandle([0.5, 0.5])
            
        elif shape_type == 'circle':
            x = start_point.x() - self.width / 10
            y = start_point.y() - self.width / 10
            roi = pg.CircleROI(
                [x, y], radius=self.width/10,
                pen=pen, hoverPen=hover_pen, handlePen=handle_pen, handleHoverPen=hover_pen
            )
            roi.addTranslateHandle([0.5, 0.5])
        
        # Style handles
        for handle in roi.getHandles():
            handle.radius = 10
            handle.buildPath()
            handle.update()
            
        return roi

    def _add_roi_to_scene(self, roi, is_adding, fill_array: np.ndarray, temp_mask: np.ndarray):
        """Add ROI to scene and lists."""
        self.roi_list.append(roi)
        self.add_list.append(is_adding)
        self.main_view.addItem(roi)
        roi.sigRegionChanged.connect(lambda: self._redraw_fill_layer(fill_array, temp_mask))
        roi.sigRegionChangeFinished.connect(lambda *_: self._record_history())
        self._redraw_fill_layer(fill_array, temp_mask)
        self._record_history()
        self._update_button_states()

    def _finish_polygon_drawing(self, is_adding, fill_array: np.ndarray, temp_mask: np.ndarray):
        """Finish polygon drawing."""
        if len(self.poly_points) >= 3:
            pen = pg.mkPen('g', width=4) if is_adding else pg.mkPen('r', width=4)
            hover_pen = pg.mkPen('b', width=4)
            handle_pen = pg.mkPen('b', width=4)
            
            roi = pg.PolyLineROI(
                self.poly_points, closed=True,
                pen=pen, hoverPen=hover_pen, handlePen=handle_pen, handleHoverPen=hover_pen
            )
            
            for handle in roi.getHandles():
                handle.radius = 10
                handle.buildPath()
                handle.update()
                
            self._add_roi_to_scene(roi, is_adding, fill_array, temp_mask)
            self.status_label.setText("Polygon added. Choose another tool or finish.")
        else:
            self.status_label.setText("A polygon needs at least three points.")

        # Clean up
        self.poly_points = []
        scatter = self.add_scatter if is_adding else self.sub_scatter
        line = self.add_line if is_adding else self.sub_line
        scatter.setData([], [])
        line.setData([], [])
        self._finish_mode()

    def _redraw_fill_layer(self, fill_array: np.ndarray, temp_mask: np.ndarray) -> None:
        """Redraw the fill layer based on current ROIs."""

        has_seed = bool(self.seed_rois)

        if not self.roi_list and not has_seed:
            fill_array.fill(0)
            temp_mask.fill(False)
            self.fill_layer.setImage(fill_array)
            return

        if self.roi_list:
            entries = [
                self._get_roi_data(roi, add)
                for roi, add in zip(self.roi_list, self.add_list)
            ]
            definition = roi_definition_from_entries(entries)
            temp_mask[:] = definition.rasterise_mask(
                image_shape=(self.height, self.width)
            )
        else:
            temp_mask.fill(False)

        fill_array[:, :, 0] = 0
        fill_array[:, :, 1] = 255
        fill_array[:, :, 2] = 0
        #fill_array[:, :, 3] = np.flip(temp_mask,axis=0) * 80
        fill_array[:, :, 3] = temp_mask * 80

        # Yellow fill for seed ROIs
        for seed_roi in self.seed_rois:
            pos = seed_roi.pos()
            size = seed_roi.size()
            x, y = int(pos[0]), int(pos[1])
            w, h = int(size[0]), int(size[1])
            
            # Clamp to image bounds
            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(self.width, x + w)
            y2 = min(self.height, y + h)
            
            w = max(0, x2 - x1)
            h = max(0, y2 - y1)
            
            if w > 0 and h > 0:
                # Yellow = Red + Green
                fill_array[y1:y1+h, x1:x1+w, 0] = 255  # Red
                fill_array[y1:y1+h, x1:x1+w, 1] = 255  # Green
                fill_array[y1:y1+h, x1:x1+w, 2] = 0    # Blue
                fill_array[y1:y1+h, x1:x1+w, 3] = 120  # Alpha (more opaque than green)
    
        self.fill_layer.setImage(fill_array, autoLevels=False, axisOrder='row-major')

    def _update_button_states(self):
        """Update the enabled state of undo and redo buttons."""
        self.buttons['undo_prev'].setEnabled(bool(self._undo_history))
        self.buttons['redo_prev'].setEnabled(bool(self._redo_history))

    def _capture_editor_state(self) -> _RoiEditorState:
        """Capture the editable shapes, seeds, and seed size."""
        roi_entries = [
            self._get_roi_data(roi, add)
            for roi, add in zip(self.roi_list, self.add_list)
        ]
        seed_entries = []
        for seed_roi in self.seed_rois:
            position = seed_roi.pos()
            size = seed_roi.size()
            seed_entries.append({
                "type": "SeedROI",
                "pos": [float(position.x()), float(position.y())],
                "size": [float(size.x()), float(size.y())],
                "add": True,
            })
        return _RoiEditorState(roi_entries, seed_entries, self.subset_size)

    def _record_history(self) -> None:
        """Record one completed editor change and discard its redo branch."""
        new_state = self._capture_editor_state()
        if new_state == self._history_state:
            return
        if self._history_state is None:
            self._history_state = new_state
            return
        self._undo_history.append(self._history_state)
        self._history_state = new_state
        self._redo_history.clear()
        self._update_button_states()

    def _remove_graphics_item(self, item) -> None:
        """Remove a pyqtgraph item, tolerating stale Qt wrappers."""
        try:
            self.main_view.removeItem(item)
        except RuntimeError:
            pass

    def _undo_last(self, fill_array: np.ndarray, temp_mask: np.ndarray):
        """Restore the previous complete editor state."""
        if not self._undo_history:
            return
        self._redo_history.append(self._capture_editor_state())
        state = self._undo_history.pop()
        self._restore_editor_state(state, fill_array, temp_mask)
        self._history_state = state
        self._update_button_states()

    def _redo_last(self, fill_array: np.ndarray, temp_mask: np.ndarray):
        """Restore the next complete editor state."""
        if not self._redo_history:
            return
        self._undo_history.append(self._capture_editor_state())
        state = self._redo_history.pop()
        self._restore_editor_state(state, fill_array, temp_mask)
        self._history_state = state
        self._update_button_states()

    def _restore_editor_state(
        self,
        state: _RoiEditorState,
        fill_array: np.ndarray,
        temp_mask: np.ndarray,
    ) -> None:
        """Rebuild the scene from a saved editor state."""
        for roi in self.roi_list:
            self._remove_graphics_item(roi)
        for seed_roi in self.seed_rois:
            self._remove_graphics_item(seed_roi)

        self.roi_list = []
        self.add_list = []
        self.seed_rois = []
        self.seed_roi = None
        self.seed = []
        self.subset_size = state.subset_size
        if self.seed_input is not None:
            self.seed_input.setText(str(self.subset_size))

        for entry in state.roi_entries:
            roi = self._create_roi_from_data(entry)
            self.roi_list.append(roi)
            self.add_list.append(bool(entry.get("add", True)))
            self.main_view.addItem(roi)
            roi.sigRegionChanged.connect(
                lambda: self._redraw_fill_layer(fill_array, temp_mask)
            )
            roi.sigRegionChangeFinished.connect(lambda *_: self._record_history())

        for entry in state.seed_entries:
            position = entry["pos"]
            size = entry["size"]
            seed_roi = self._create_seed_roi(position, size, fill_array, temp_mask)
            self.seed_rois.append(seed_roi)
            self.seed_roi = seed_roi

        self._redraw_fill_layer(fill_array, temp_mask)

    def _save_interactive_roi(self) -> None:
        """Save the current ROI to a YAML file. This only works with the interactive GUI."""
        _require_gui_dependencies()
        filename, _ = QtWidgets.QFileDialog.getSaveFileName(self.main_window, 'Save ROI', 'roi_interactive.yaml', filter='YAML Files (*.yaml)')

        if filename:

            # Ensure extension is added if user doesn't include it
            if filename and not filename.endswith('.yaml'):
                filename += '.yaml'

            serialized = [
                self._get_roi_data(roi, add) 
                for roi, add in zip(self.roi_list, self.add_list)
            ]

            # add seed ROIs to serialized data
            for seed_roi in self.seed_rois:
                pos = seed_roi.pos()
                size = seed_roi.size()
                seed_data = {
                    'type': 'SeedROI',
                    'pos': [int(np.floor(pos.x())), int(np.floor(pos.y()))],
                    'size': [int(size.x()), int(size.y())],
                    'add': True
                }
                serialized.append(seed_data)

            with open(filename, 'w') as f:
                yaml.dump(serialized, f, sort_keys=False)

    def _open_interactive_roi(self, fill_layer: np.ndarray, temp_mask: np.ndarray):
        """Open ROI from a YAML file. This only works with the interactive GUI."""
        _require_gui_dependencies()
        filename, _ = QtWidgets.QFileDialog.getOpenFileName(
            self.main_window, 'Open ROI', filter='YAML Files (*.yaml)'
        )
        if filename:
            with open(filename, 'r') as f:
                data = yaml.safe_load(f)

            # Clear existing ROIs
            for roi in self.roi_list:
                self.main_view.removeItem(roi)
            self.roi_list = []
            self.add_list = []

            for seed_roi in self.seed_rois:
                self._remove_graphics_item(seed_roi)
            self.seed_rois = []
            self.seed_roi = None

            for entry in data:
                if entry.get('type') == 'SeedROI':
                    # Restore the seed ROI
                    x, y = entry['pos']
                    #y = self.height - y  # convert to graphics coordinates
                    w,h = entry.get('size', [21, 21])  # fallback default
                    #y = self.width-y
                    seed_roi = self._create_seed_roi(
                        [x, y], [w, h], fill_layer, temp_mask
                    )
                    self.seed_rois.append(seed_roi)
                    self.seed_roi = seed_roi

                else:
                    # Restore standard ROI
                    roi = self._create_roi_from_data(entry)
                    self.roi_list.append(roi)
                    self.add_list.append(entry['add'])
                    self.main_view.addItem(roi)
                    roi.sigRegionChanged.connect(lambda: self._redraw_fill_layer(fill_layer, temp_mask))
                    roi.sigRegionChangeFinished.connect(lambda *_: self._record_history())

            self._redraw_fill_layer(fill_layer, temp_mask)
            self._record_history()
            self._update_button_states()
            
    def _create_roi_from_data(self, entry):
        """Create ROI object from saved data."""
        roi_type = entry['type']
        is_adding = entry['add']
        
        pen = pg.mkPen('g', width=4) if is_adding else pg.mkPen('r', width=4)
        hover_pen = pg.mkPen('b', width=4)
        handle_pen = pg.mkPen('b', width=4)
        
        if roi_type == 'RectROI':

            x,y = entry['pos']
            w,h = entry.get('size')
            roi = pg.RectROI([x,y], [w,h], pen=pen, 
                             hoverPen=hover_pen, handlePen=handle_pen,
                             handleHoverPen=hover_pen)

            roi.addScaleHandle([1, 0], [0.0, 1.0])
            roi.addScaleHandle([0, 1], [1.0, 0.0])
            roi.addScaleHandle([0, 0], [1.0, 1.0])
            roi.addTranslateHandle([0.5, 0.5])

        elif roi_type == 'CircleROI':
            x,y = entry['pos']
            w,h = entry.get('size')
            x = x-w/2.0
            y = y-h/2.0
            roi = pg.CircleROI([x,y], [w,h], pen=pen, 
                               hoverPen=hover_pen, handlePen=handle_pen, 
                               handleHoverPen=hover_pen)
            roi.addTranslateHandle([0.5, 0.5])

        elif roi_type == 'PolyLineROI':
            points = [QtCore.QPointF(p[0], p[1]) for p in entry['points']]
            roi = pg.PolyLineROI(points, closed=True,pen=pen, 
                                 hoverPen=hover_pen, handlePen=handle_pen,
                                 handleHoverPen=hover_pen)

        else:
            raise TypeError(f"Unsupported ROI type: {roi_type}")

        #update handle sizes
        for handle in roi.getHandles():
            handle.radius = 10
            handle.buildPath()
            handle.update()
            
        return roi

    def _finish(self):
        """Finish ROI selection and close the GUI, with a check for empty seed."""

        self._finalize_seed_selection()

        if self.require_seed and not self.seed:
            reply = QtWidgets.QMessageBox.question(
                self.main_window,
                "Exit Confirmation",
                "No Seed location has been selected for reliability guided DIC. Are you sure you want to continue?",
                QtWidgets.QMessageBox.StandardButton.Yes | QtWidgets.QMessageBox.StandardButton.No,
                QtWidgets.QMessageBox.StandardButton.No
            )
            if reply == QtWidgets.QMessageBox.StandardButton.No:
                return

        self.main_window.close()
        pg.QtWidgets.QApplication.quit()



    def _finalize_seed_selection(self) -> None:
        """Process the final mask and seed location."""
        #mask = np.flipud(temp_mask.T)

        self.seed = []
        for seed_roi in self.seed_rois:
            pos = seed_roi.pos()
            x = int(np.floor(pos.x()))
            y = int(np.floor(pos.y()))
            self.seed.extend([x, y])

            #if not mask[y, x]:
            #    raise ValueError(f"Seed location [{x}, {y}] is not within the mask")
            #print(f"Final seed location: [{x}, {y}]")

    def _get_roi_data(self, roi_element, add: bool):
        """Extract data from ROI element for serialization."""
        if isinstance(roi_element, pg.RectROI):
            return {
                'type': 'RectROI',
                'pos': [float(roi_element.pos().x()), float(roi_element.pos().y())],
                'size': [float(roi_element.size().x()), float(roi_element.size().y())],
                'add': bool(add)
            }
        elif isinstance(roi_element, pg.CircleROI):
            return {
                'type': 'CircleROI',
                'pos': [float(roi_element.pos().x())+float(roi_element.size().x())/2.0,float(roi_element.pos().y())+float(roi_element.size().y())/2.0],
                'size': [float(roi_element.size().x()), float(roi_element.size().y())],
                'add': bool(add)
            }
        elif isinstance(roi_element, pg.PolyLineROI):
            handle_pos = roi_element.getLocalHandlePositions()
            roi_pos = roi_element.pos()
            points = [[float(p[1].x() + roi_pos.x()), float(p[1].y() + roi_pos.y())] for p in handle_pos]
            return {
                'type': 'PolyLineROI',
                'points': points,
                'add': bool(add)
            }
        else:
            raise TypeError(f"Unsupported ROI type: {type(roi_element)}")
    

    def reset_mask(self):
        """
        Completely resets the roi mask to 0s.
        """
        self.mask[:] = False;



    def rect_boundary(self, left: int, right: int, top: int, bottom: int) -> None:
        """
        Defines a central rectangular region of interest (ROI) excluding
        surrounding pixels defined by input arguments"
        
        Parameters
        ----------
            left (int): Number of px to exclude from left edge.
            right (int): Number of px to exclude from the right edge.
            top (int): Number of px to exclude from the top edge.
            bottom (int): Number of px to exclude from the bottom edge.
        """
        self.reset_mask()
        self.mask[bottom:(self.ref_image.shape[0]-top), left:(self.ref_image.shape[1])-right] = 255
        self.__roi_selected = True

    def rect_region(self, x: int, y: int, size_x: int, size_y: int ) -> None:
        """
        Select a rectangular region of interest (ROI) in the reference image.

        The rectangle is defined by its top-left corner and size. The region is
        automatically clipped to the image bounds. The selected area is marked
        in the internal mask and flags the ROI as selected.

        Parameters
        ----------
        x : int
            X-coordinate (column index) of the top-left corner of the rectangle.
        y : int
            Y-coordinate (row index) of the top-left corner of the rectangle.
        size_x : int
            Width of the rectangular region in pixels.
        size_y : int
            Height of the rectangular region in pixels.

        Returns
        -------
        None
        """
        
        top    = max(0, y)
        bottom = min(self.ref_image.shape[0],y+size_y)
        left   = max(0, x)
        right  = min(self.ref_image.shape[1],x+size_x)

        # Apply the mask in the subset region
        self.mask[top:bottom, left:right] = 255
        self.__roi_selected = True




    def save_image(self, filename: str | Path) -> None:
        """
        Save the ROI overlayed over the reference image in .tiff image format.

        Parameters
        ----------
        filename : str or pathlib.Path
            Filename of image

        Raises
        ------
        ValueError
            If no ROI has been selected
        """
        if not self.__roi_selected:
            raise ValueError("No ROI selected with \'interactive_selection\', \'rect_boundary\', \'read_array\' or \'rect_region\'. ")

        image = self.ref_image
        if image.ndim == 2:
            image = cv2.normalize(
                image, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U
            )
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.ndim == 3 and image.shape[2] == 3:
            if image.dtype != np.uint8:
                image = cv2.normalize(
                    image, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U
                )
            else:
                image = image.copy()
        else:
            raise ValueError("Reference image must be grayscale or 3-channel colour.")

        overlay = image.copy()
        overlay[self.mask] = (0, 255, 0)
        result = cv2.addWeighted(image, 0.6, overlay, 0.4, 0)
        cv2.imwrite(str(filename), result)




    def save_array(self, filename: str | Path, binary: bool=False) -> None:
        """
        Save the ROI mask as a numpy binary or text file.

        Parameters
        ----------
        filename : str or pathlib.Path
            filename given to saved ROI mask
        binary : bool
            If True, saves from as a .npy binary file. 
            If False, saves to a space delimited text file.

        Raises
        ------
        ValueError
            If no ROI has been selected.
        """
        if not self.__roi_selected:
            raise ValueError("No ROI selected with \'interactive_selection\', \'rect_boundary\', \'read_array\' or \'rect_region\'. ")
        
        if binary:
            np.save(filename, self.mask)
        else:
            np.savetxt(filename, self.mask, fmt='%d', delimiter=' ')


    def read_array(self, filename: str | Path, binary: bool = False) -> None:
        """
        Load the ROI mask from a binary or text file and store it in `self.mask`.

        Parameters
        ----------
        filename : str or pathlib.Path
            Path to the file to load.
        binary : bool
            If True, loads from a .npy binary file. If False, loads from a text file.

        Raises
        ------
        FileNotFoundError
            If the specified file does not exist.
        ValueError
            If the loaded data is not a valid mask.
        """

        if not os.path.exists(filename):
            raise FileNotFoundError(f"File '{filename}' does not exist.")

        if binary:
            self.mask = np.load(filename)
        else:
            self.mask = np.loadtxt(filename, dtype=bool, delimiter=' ')

        # Optional: check if the loaded data is a proper binary mask (0s and 1s)
        if not np.isin(self.mask, [0, 1]).all():
            raise ValueError("Loaded ROI mask contains values other than 0 and 1.")

        self.__roi_selected = True


    def save_yaml(self,  filename: str | Path) -> None:
        """
        Save the current ROI to a YAML file. This only works with the after having run the interactive GUI.

        Parameters
        ----------
        filename : str or pathlib.Path
            Filename of the YAML file to save the ROI data.

        Raises
        ------
        ValueError
            If no ROI has been selected.
        """

        if filename:

            # Ensure extension is added if user doesn't include it
            if filename and not filename.endswith('.yaml'):
                filename += '.yaml'

            serialized = [
                self._get_roi_data(roi, add) 
                for roi, add in zip(self.roi_list, self.add_list)
            ]

            # add seed ROIs to serialized data
            for seed_roi in self.seed_rois:
                pos = seed_roi.pos()
                size = seed_roi.size()
                seed_data = {
                    'type': 'SeedROI',
                    'pos': [int(np.floor(pos.x())), int(np.floor(pos.y()))],
                    'size': [int(size.x()), int(size.y())],
                    'add': True
                }
                serialized.append(seed_data)

            with open(filename, 'w') as f:
                yaml.dump(serialized, f, sort_keys=False)

    def read_yaml(self, filename: str | Path) -> None:
        """
        Load ROI geometry from a YAML file without initialising the GUI.

        The YAML format is the same one written by the interactive ROI tool.
        Rectangular, circular, and polygonal entries are applied directly to
        ``self.mask`` in file order, while ``SeedROI`` entries populate
        ``self.seed``.
        """
        if not os.path.exists(filename):
            raise FileNotFoundError(f"File {filename!r} does not exist.")

        with open(filename, "r") as f:
            data = yaml.safe_load(f)

        if data is None:
            data = []
        if not isinstance(data, list):
            raise ValueError("Loaded ROI YAML must contain a list of ROI entries.")

        definition = load_roi_yaml(filename)
        temp_mask = definition.rasterise_mask(image_shape=self.ref_image.shape[:2])
        self.roi_list = []
        self.add_list = []
        self.seed_rois = []
        self.seed_roi = None
        self.seed = []

        for entry in data:
            if not isinstance(entry, dict) or "type" not in entry:
                raise ValueError("Loaded ROI YAML contains an invalid ROI entry.")

            roi_type = entry["type"]
            if roi_type == "SeedROI":
                x, y = entry["pos"]
                self.seed.extend([int(np.floor(x)), int(np.floor(y))])
                continue

            if roi_type not in {"RectROI", "CircleROI", "PolyLineROI"}:
                raise TypeError(f"Unsupported ROI type: {roi_type}")

        self.mask = temp_mask
        self.__roi_selected = True


    def show_image(self) -> None:
        """
        Displays the current mask in grayscale.

        Raises
        ------
            ValueError: If no ROI is selected.
        """

        # Convert grayscale image to 3-channel if needed
        if self.ref_image.ndim == 2:
            ref_image_color = cv2.cvtColor(self.ref_image.astype(np.uint8), cv2.COLOR_GRAY2BGR)
        else:
            ref_image_color = self.ref_image

        # Create a green mask image
        if self.ref_image.ndim == 3:
            green_mask = np.zeros_like(self.ref_image)
        elif self.ref_image.ndim == 2:
            h, w = self.ref_image.shape
            green_mask = np.zeros((h, w, 3), dtype=self.ref_image.dtype)
        else:
            raise ValueError(f"Unsupported image shape: {self.ref_image.shape}")

        # Apply the green mask
        green_mask[self.mask, :] = [0, 255, 0]

        # Blend the original image and the green mask
        blended = ref_image_color.astype(float) * 0.7 + green_mask.astype(float) * 0.3
        blended = blended.astype(np.uint8)

        # Display using Matplotlib
        plt.figure()
        plt.imshow(blended)
        plt.axis('off')
        plt.tight_layout()
        plt.show()


class CustomMainWindow(QtWidgets.QWidget if QtWidgets is not None else object):
    
    def __init__(self, dic_obj=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.dic_obj = dic_obj
        
    def closeEvent(self, event):
        if self.dic_obj:
            # Force finalization before checking seed
            self.dic_obj._finalize_seed_selection()
            
            if self.dic_obj.require_seed and not self.dic_obj.seed:
                reply = QtWidgets.QMessageBox.question(
                    self,
                    "Exit Confirmation",
                    "No Seed location has been selected for reliability guided DIC. Are you sure you want to continue?",
                    QtWidgets.QMessageBox.StandardButton.Yes | QtWidgets.QMessageBox.StandardButton.No,
                    QtWidgets.QMessageBox.StandardButton.No
                )
                if reply == QtWidgets.QMessageBox.StandardButton.No:
                    event.ignore()
                    return
        event.accept()
