import * as React from "react";
import {type IReactionDisposer, makeObservable, observable, reaction} from "mobx";
import {observer} from "mobx-react";
import {type Subscription} from "rxjs";

// NOTE: The ONNX-based SourceDetectionService is intentionally left wired
// out for now (its source file is untouched) in favour of the lighter
// downsample + Gaussian-fit GaussianSourceDetectionService below. Swap the
// import/call back to SourceDetectionService.Instance.detectVisibleSources
// to re-enable the ML ensemble detector.
import {GaussianSourceDetectionService, type SourceDetection, TileService} from "services";
import {AppStore} from "stores";
import {type FrameStore} from "stores/Frame";

import "./SourceDetectionOverlayComponent.scss";

interface SourceDetectionOverlayComponentProps {
    frame: FrameStore;
    width: number;
    height: number;
    top: number;
    left: number;
}

const DETECTION_DEBOUNCE_MS = 350;
// Source detection should not run as soon as a file is opened. Instead the
// zoom level at the time the frame is mounted is recorded as the baseline,
// and detection is only triggered once the user has zoomed in beyond this
// multiplier relative to that baseline.
const ZOOM_TRIGGER_MULTIPLIER = 3;
// One color per class across both the ACDC and Roboflow Universe models, so
// the 9-class ensemble output stays visually distinguishable. Unknown/future
// class names fall back to the default cyan below.
const CLASS_COLORS: Record<string, string> = {
    point: "#00e5ff",
    galaxy: "#60a5fa",
    star: "#facc15",
    arc: "#f97316",
    jet: "#ef4444",
    diffuse: "#a78bfa",
    extended_ring: "#ec4899",
    nebula: "#34d399",
    shell: "#38bdf8",
    planet: "#fbbf24"
};
const DEFAULT_DETECTION_COLOR = "#00e5ff";
// The Gaussian-fit detector reports one class ("gaussian"), so its circled
// regions are colored by confidence band instead of by class: blue below
// 90%, green from 90-95%, and white from 95% up. Connected sources that do
// not produce a credible Gaussian ellipse use a separate orange dashed box.
const GAUSSIAN_CLASS_NAME = "gaussian";
const NON_GAUSSIAN_CLASS_NAME = "non-gaussian";
const NON_GAUSSIAN_COLOR = "#ff6b35";
const GAUSSIAN_CONFIDENCE_BANDS: Array<{minConfidence: number; color: string}> = [
    {minConfidence: 0.95, color: "#ffffff"},
    {minConfidence: 0.9, color: "#22c55e"},
    {minConfidence: 0, color: "#3b82f6"}
];

function getGaussianConfidenceColor(confidence: number): string {
    const band = GAUSSIAN_CONFIDENCE_BANDS.find(candidate => confidence >= candidate.minConfidence);
    return band?.color ?? DEFAULT_DETECTION_COLOR;
}

@observer
export class SourceDetectionOverlayComponent extends React.Component<SourceDetectionOverlayComponentProps> {
    @observable.ref private detections: SourceDetection[] = [];
    @observable private isDetecting = false;

    private readonly frame: FrameStore;
    private canvas: HTMLCanvasElement | null = null;
    private debounceHandle: ReturnType<typeof setTimeout> | undefined;
    private watchdogHandle: ReturnType<typeof setInterval> | undefined;
    private requestGeneration = 0;
    private rawTileRetryCount = 0;
    private shouldRerun = false;
    private lastCompletedCacheKey: string | undefined;
    private frameDisposer: IReactionDisposer | undefined;
    private tileSubscription: Subscription | undefined;
    // Zoom level recorded when the file was opened; detection stays disabled
    // until the frame is zoomed in beyond ZOOM_TRIGGER_MULTIPLIER times this value.
    private baselineZoom: number | undefined;

    constructor(props: SourceDetectionOverlayComponentProps) {
        super(props);
        this.frame = props.frame;
        makeObservable(this);
    }

    componentDidMount() {
        // This overlay is mounted for one frame. Capture it outside MobX's
        // tracked callbacks: mobx-react intentionally rejects reading React
        // props from inside a reaction (and tile delivery can itself happen
        // while another observable action is being tracked).
        const frame = this.frame;
        // Record the zoom level at file-open time as the baseline. Detection
        // is not run immediately; it only becomes active once the user zooms
        // in beyond ZOOM_TRIGGER_MULTIPLIER times this baseline (see scheduleDetection).
        this.baselineZoom = this.getEffectiveZoom(frame);
        AppStore.Instance.logStore.addInfo("Automatic source detection armed.", ["source-detection"]);
        this.frameDisposer = reaction(
            () => {
                const view = frame.requiredFrameView;
                // Keep the scheduling callback outside the tracked expression.
                // Otherwise its isDetecting read becomes an autorun dependency and
                // every detection completion immediately schedules another run.
                return [frame.zoomLevel, frame.spatialReference?.zoomLevel, frame.center.x, frame.center.y, frame.channel, frame.stokes, view.xMin, view.yMin, view.xMax, view.yMax, view.mip];
            },
            this.scheduleDetection,
            {fireImmediately: false}
        );

        this.tileSubscription = TileService.Instance.tileStream.subscribe(message => {
            if (message.fileId === frame.id && message.channel === frame.channel && message.stokes === frame.stokes) {
                this.scheduleDetection();
            }
        });
        this.watchdogHandle = setInterval(() => {
            const cacheKey = GaussianSourceDetectionService.Instance.getCacheKey(frame);
            if (cacheKey !== this.lastCompletedCacheKey) {
                this.scheduleDetection();
            }
        }, 1500);
        this.drawOverlay();
    }

    componentDidUpdate() {
        this.drawOverlay();
    }

    componentWillUnmount() {
        this.requestGeneration++;
        clearTimeout(this.debounceHandle);
        clearInterval(this.watchdogHandle);
        this.frameDisposer?.();
        this.tileSubscription?.unsubscribe();
    }

    private setCanvasRef = (canvas: HTMLCanvasElement | null) => {
        this.canvas = canvas;
    };

    private scheduleDetection = () => {
        if (!this.isZoomedInPastTrigger()) {
            // Zoom hasn't crossed the trigger multiplier yet: keep detection
            // disabled and clear any stale detections left from a previous run.
            if (this.detections.length > 0 || this.lastCompletedCacheKey !== undefined) {
                this.requestGeneration++;
                clearTimeout(this.debounceHandle);
                this.isDetecting = false;
                this.shouldRerun = false;
                this.detections = [];
                this.lastCompletedCacheKey = undefined;
                this.drawOverlay();
            }
            return;
        }
        if (this.isDetecting) {
            this.shouldRerun = true;
            return;
        }
        clearTimeout(this.debounceHandle);
        const generation = ++this.requestGeneration;
        this.rawTileRetryCount = 0;

        this.debounceHandle = setTimeout(() => {
            void this.runDetection(generation);
        }, DETECTION_DEBOUNCE_MS);
    };

    private async runDetection(generation: number) {
        const frame = this.frame;
        const effectiveZoom = this.getEffectiveZoom(frame);
        if (generation !== this.requestGeneration) {
            return;
        }

        this.isDetecting = true;
        this.drawOverlay();
        if (this.rawTileRetryCount === 0) {
            console.info("Source-detecting...", {
                fileId: frame.id,
                channel: frame.channel,
                stokes: frame.stokes,
                zoom: effectiveZoom,
                viewport: frame.requiredFrameView
            });
            AppStore.Instance.logStore.addInfo("Source-detecting...", ["source-detection"]);
        }
        try {
            const result = await GaussianSourceDetectionService.Instance.detectVisibleSources(frame);
            if (generation !== this.requestGeneration) {
                console.info("[SourceDetection] Discarded result for a stale viewport");
                return;
            }
            if (!result) {
                console.warn("[SourceDetection] Visible raw tiles are not ready");
                if (this.rawTileRetryCount < 10) {
                    this.rawTileRetryCount++;
                    this.debounceHandle = setTimeout(() => void this.runDetection(generation), DETECTION_DEBOUNCE_MS);
                } else {
                    AppStore.Instance.logStore.addWarning("Source detection stopped: visible image tiles are not ready.", ["source-detection"]);
                }
                return;
            }
            if (result.cacheKey !== GaussianSourceDetectionService.Instance.getCacheKey(frame)) {
                console.info("[SourceDetection] Discarded result because the viewport changed");
                return;
            }
            this.detections = result.detections;
            this.lastCompletedCacheKey = result.cacheKey;
            console.info(`[SourceDetection] Selected ${this.detections.length} source(s)`);
            AppStore.Instance.logStore.addInfo(`Source detection selected ${this.detections.length} source(s).`, ["source-detection"]);
        } catch (error) {
            if (generation === this.requestGeneration) {
                console.error("[SourceDetection] Inference failed", error);
                AppStore.Instance.logStore.addError(`Source detection failed: ${error instanceof Error ? error.message : String(error)}`, ["source-detection"]);
                // Keep whatever was last displayed instead of clearing to
                // empty: a transient failure (e.g. one WASM inference call
                // erroring out) should not make every previously found
                // source vanish from the overlay after a pan/zoom.
            }
        } finally {
            if (generation === this.requestGeneration) {
                this.isDetecting = false;
                // The canvas is drawn imperatively, and render() does not read
                // detections or isDetecting. Redraw explicitly when inference
                // completes so new results become visible.
                this.drawOverlay();
                if (this.shouldRerun) {
                    this.shouldRerun = false;
                    this.scheduleDetection();
                }
            }
        }
    }

    private getEffectiveZoom = (frame: FrameStore) => {
        return frame.spatialReference?.zoomLevel ?? frame.zoomLevel;
    };

    /** Whether the current zoom has crossed ZOOM_TRIGGER_MULTIPLIER times the zoom recorded when the file was opened. */
    private isZoomedInPastTrigger = () => {
        if (this.baselineZoom === undefined || !Number.isFinite(this.baselineZoom) || this.baselineZoom <= 0) {
            return true;
        }
        const currentZoom = this.getEffectiveZoom(this.frame);
        return currentZoom > this.baselineZoom * ZOOM_TRIGGER_MULTIPLIER;
    };

    private drawOverlay = () => {
        const canvas = this.canvas;
        if (!canvas) {
            return;
        }

        const {frame, width, height} = this.props;
        const pixelRatio = AppStore.Instance.pixelRatio;
        const canvasWidth = Math.max(1, Math.round(width * pixelRatio));
        const canvasHeight = Math.max(1, Math.round(height * pixelRatio));
        if (canvas.width !== canvasWidth || canvas.height !== canvasHeight) {
            canvas.width = canvasWidth;
            canvas.height = canvasHeight;
        }

        const context = canvas.getContext("2d");
        if (!context) {
            return;
        }
        context.clearRect(0, 0, canvas.width, canvas.height);
        context.save();
        context.scale(pixelRatio, pixelRatio);

        const view = frame.requiredFrameView;
        const scaleX = width / (view.xMax - view.xMin);
        const scaleY = height / (view.yMax - view.yMin);
        context.lineWidth = 1.5;
        context.font = "11px sans-serif";
        context.textBaseline = "top";

        for (let index = 0; index < this.detections.length; index++) {
            const detection = this.detections[index];
            const [imageCenterX, imageCenterY, imageRadiusX, imageRadiusY, angleDegrees] = detection.ellipsePx;
            const centerX = (imageCenterX - view.xMin) * scaleX;
            const centerY = (view.yMax - imageCenterY) * scaleY;
            const radiusX = imageRadiusX * scaleX;
            const radiusY = imageRadiusY * scaleY;
            if (centerX + radiusX < 0 || centerY + radiusY < 0 || centerX - radiusX > width || centerY - radiusY > height) {
                continue;
            }

            const isGaussianDetection = detection.className === GAUSSIAN_CLASS_NAME;
            const isNonGaussianDetection = detection.className === NON_GAUSSIAN_CLASS_NAME;
            const color = isGaussianDetection ? getGaussianConfidenceColor(detection.confidence) : isNonGaussianDetection ? NON_GAUSSIAN_COLOR : (CLASS_COLORS[detection.className] ?? DEFAULT_DETECTION_COLOR);
            context.strokeStyle = color;
            context.fillStyle = color;
            context.save();
            if (isNonGaussianDetection) {
                const [bboxX, bboxY, bboxWidth, bboxHeight] = detection.bboxPx;
                context.setLineDash([5, 3]);
                context.strokeRect((bboxX - view.xMin) * scaleX, (view.yMax - bboxY - bboxHeight) * scaleY, bboxWidth * scaleX, bboxHeight * scaleY);
            } else {
                context.translate(centerX, centerY);
                context.rotate((-angleDegrees * Math.PI) / 180);
                context.beginPath();
                context.ellipse(0, 0, Math.max(radiusX, 2), Math.max(radiusY, 2), 0, 0, Math.PI * 2);
                context.stroke();
            }
            context.restore();
            // The Gaussian-fit detector circles regions without a class/confidence label.
            if (!isGaussianDetection && !isNonGaussianDetection) {
                const labelX = centerX + Math.max(radiusX, 4) + 2;
                const labelY = centerY - 7;
                context.fillText(detection.className, labelX, labelY);
                context.fillText(`conf ${detection.confidence.toFixed(3)}`, labelX, labelY + 13);
            }
        }

        if (this.isDetecting) {
            context.fillStyle = "rgba(0, 0, 0, 0.65)";
            context.fillRect(8, 8, 92, 22);
            context.fillStyle = "#ffffff";
            context.textBaseline = "middle";
            context.fillText("Detecting…", 16, 19);
        }
        context.restore();
    };

    render() {
        const {width, height, top, left} = this.props;
        return <canvas ref={this.setCanvasRef} className="source-detection-overlay" style={{width, height, top, left}} />;
    }
}
