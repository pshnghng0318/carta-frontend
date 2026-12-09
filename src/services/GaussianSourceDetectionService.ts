import {type FrameStore} from "stores/Frame";

import {type SourceDetection} from "./SourceDetectionService";
import {type RawRasterROI, TileService} from "./TileService";

// Lightweight, non-ML alternative to SourceDetectionService: the viewport
// raster is first downsampled (box-averaged) onto a coarse grid to cheaply
// locate candidate peaks. Each peak then seeds a region grown outward from
// its brightest full-resolution pixel, up to the size of the whole image if
// the data supports it, and the grown region is fit with an elliptical 2D
// Gaussian using a closed-form log-linear (Caruana-style) regression - i.e.
// the fit itself is solved in log-intensity space rather than by raw image
// moments. No ONNX model is involved.

// CARTA's ZFP worker restores blank/NaN pixels as -FLT_MAX because some
// shader implementations cannot reliably test NaN.
const CARTA_BLANK_PIXEL = -3.402823466e38;

/** Box-average block size (in ROI sample pixels) used to build the coarse peak-search grid. */
const DOWNSAMPLE_FACTOR = 4;
/** A coarse cell must exceed background + this many robust-sigma to be a peak candidate. */
const BACKGROUND_SIGMA_THRESHOLD = 6;
/** Cap on how many coarse peaks are promoted to a full-resolution Gaussian fit, strongest first. */
const MAX_COARSE_PEAKS = 400;
/** Pixels are included in a fitted region while their signal exceeds this many robust-sigma; the
 *  region is otherwise free to grow up to the full image extent (the "initial major/minor axis"
 *  of every fit is effectively the whole image, only truncated by where the signal drops off). */
const GROWTH_SIGMA_THRESHOLD = 3;
/** Safety cap on how many pixels a single region-growing pass may visit. */
const MAX_REGION_PIXELS = 20000;
/** A source is circled down to this minimum full major-axis length (in image pixels); anything
 *  fitted smaller is treated as an unresolved noise spike rather than a real, sized source. */
const MIN_MAJOR_AXIS_IMAGE_PX = 3;
/** A 6-parameter conic (log-Gaussian) fit needs at least 6 independent pixels to be solvable at
 *  all. A small, compact source (down to MIN_MAJOR_AXIS_IMAGE_PX) naturally has very few pixels
 *  above the region-growing cutoff, so the gate is kept at this bare mathematical minimum rather
 *  than a larger, more "comfortable" sample count that would silently exclude small sources. */
const MIN_REGION_SAMPLES = 6;
/** Same-source de-duplication threshold on ellipse bounding-box IoU, kept as a safety net. */
const OVERLAP_IOU_THRESHOLD = 0.3;
/** Coarse peaks within this many sample-grid cells of a stronger peak are suppressed, since they
 *  are almost certainly noise bumps or wing structure on the same physical source rather than a
 *  second, distinct object. */
const PEAK_MIN_SEPARATION_CELLS = 2;
/** A fit below this R^2 is retained as an irregular/non-Gaussian source rather than discarded. */
const ELLIPTICAL_CONFIDENCE_THRESHOLD = 0.3;
/** Maximum number of circled regions returned per detection pass. */
const MAX_RESULTS = 300;
/** Overlay class names used to distinguish clean ellipses from irregular connected emission. */
const GAUSSIAN_CLASS_NAME = "gaussian";
const NON_GAUSSIAN_CLASS_NAME = "non-gaussian";
/** Full major/minor axis lengths are twice the fitted FWHM, so each ellipse radius is one FWHM. */
const FWHM_SIGMA_FACTOR = 2 * Math.sqrt(2 * Math.log(2));

interface GaussianDetectionResult {
    cacheKey: string;
    detections: SourceDetection[];
}

function isValidSciencePixel(value: number): boolean {
    return Number.isFinite(value) && value > CARTA_BLANK_PIXEL / 2;
}

interface CoarseGrid {
    values: Float32Array;
    counts: Int32Array;
    width: number;
    height: number;
}

interface RegionSample {
    imageX: number;
    imageY: number;
    signal: number;
}

/** Coefficients of the log-intensity conic fit: ln(signal) ~= c0 + c1*x + c2*y + c3*x^2 + c4*y^2 + c5*x*y. */
type LogFitCoefficients = [number, number, number, number, number, number];

export class GaussianSourceDetectionService {
    private static staticInstance: GaussianSourceDetectionService;

    public static get Instance() {
        if (!GaussianSourceDetectionService.staticInstance) {
            GaussianSourceDetectionService.staticInstance = new GaussianSourceDetectionService();
        }
        return GaussianSourceDetectionService.staticInstance;
    }

    private readonly resultCache = new Map<string, SourceDetection[]>();

    private constructor() {}

    getCacheKey(frame: FrameStore): string {
        const view = frame.requiredFrameView;
        const zoom = frame.spatialReference?.zoomLevel ?? frame.zoomLevel;
        return ["gaussian", frame.id, frame.channel, frame.stokes, zoom.toFixed(4), view.mip, view.xMin.toFixed(2), view.yMin.toFixed(2), view.xMax.toFixed(2), view.yMax.toFixed(2)].join(":");
    }

    /** Downsample-then-Gaussian-fit detection of every visible source in the current viewport. */
    async detectVisibleSources(frame: FrameStore): Promise<GaussianDetectionResult | null> {
        const cacheKey = this.getCacheKey(frame);
        const cached = this.resultCache.get(cacheKey);
        if (cached) {
            console.info(`[GaussianSourceDetection] Cache hit with ${cached.length} source(s)`);
            return {cacheKey, detections: cached};
        }

        const roi = TileService.Instance.getVisibleRasterROI(frame);
        if (!roi) {
            return null;
        }

        const grid = this.buildCoarseGrid(roi);
        const {median, robustSigma} = this.estimateBackground(grid.values, grid.counts);
        const threshold = median + BACKGROUND_SIGMA_THRESHOLD * robustSigma;
        const rawPeaks = this.findCoarsePeaks(grid, threshold);
        const peaks = this.suppressNearbyPeaks(rawPeaks);
        peaks.sort((a, b) => b.value - a.value);
        const limitedPeaks = peaks.slice(0, MAX_COARSE_PEAKS);

        // Shared across every peak in this pass: once a pixel has been
        // absorbed into one source's region it is not regrown into another,
        // so several coarse peaks landing on the same extended blob collapse
        // into a single fit instead of duplicating work.
        const claimed = new Uint8Array(roi.width * roi.height);
        const fitted: SourceDetection[] = [];
        for (const peak of limitedPeaks) {
            const detection = this.fitGaussianAtPeak(roi, peak, median, robustSigma, claimed, fitted.length);
            if (detection) {
                fitted.push(detection);
            }
        }

        const deduplicated = this.suppressOverlapping(fitted);
        const detections = deduplicated.sort((a, b) => b.peakFlux - a.peakFlux).slice(0, MAX_RESULTS);
        const ellipticalCount = detections.filter(detection => detection.className === GAUSSIAN_CLASS_NAME).length;
        console.info(
            `[GaussianSourceDetection] rawPeaks=${rawPeaks.length}, coarsePeaks=${peaks.length}, candidates=${fitted.length}, deduplicated=${deduplicated.length}, elliptical=${ellipticalCount}, nonElliptical=${detections.length - ellipticalCount}, displayed=${detections.length}`
        );
        this.resultCache.set(cacheKey, detections);
        this.trimCache();
        return {cacheKey, detections};
    }

    /** Box-average the ROI onto a DOWNSAMPLE_FACTOR-sized coarse grid, ignoring blank pixels. */
    private buildCoarseGrid(roi: RawRasterROI): CoarseGrid {
        const width = Math.max(1, Math.ceil(roi.width / DOWNSAMPLE_FACTOR));
        const height = Math.max(1, Math.ceil(roi.height / DOWNSAMPLE_FACTOR));
        const values = new Float32Array(width * height);
        const counts = new Int32Array(width * height);
        for (let y = 0; y < roi.height; y++) {
            const coarseY = Math.min(height - 1, Math.floor(y / DOWNSAMPLE_FACTOR));
            for (let x = 0; x < roi.width; x++) {
                const value = roi.data[y * roi.width + x];
                if (!isValidSciencePixel(value)) {
                    continue;
                }
                const coarseX = Math.min(width - 1, Math.floor(x / DOWNSAMPLE_FACTOR));
                const coarseIndex = coarseY * width + coarseX;
                values[coarseIndex] += value;
                counts[coarseIndex] += 1;
            }
        }
        for (let index = 0; index < values.length; index++) {
            if (counts[index] > 0) {
                values[index] /= counts[index];
            }
        }
        return {values, counts, width, height};
    }

    /** Robust background level (median) and noise scale (MAD-derived sigma) over valid coarse cells. */
    private estimateBackground(values: Float32Array, counts: Int32Array): {median: number; robustSigma: number} {
        const samples: number[] = [];
        for (let index = 0; index < values.length; index++) {
            if (counts[index] > 0) {
                samples.push(values[index]);
            }
        }
        if (samples.length === 0) {
            return {median: 0, robustSigma: 0};
        }
        samples.sort((a, b) => a - b);
        const median = samples[Math.floor((samples.length - 1) / 2)];
        const deviations = samples.map(value => Math.abs(value - median)).sort((a, b) => a - b);
        const mad = deviations[Math.floor((deviations.length - 1) / 2)];
        // 1.4826 converts MAD to a Gaussian-equivalent standard deviation.
        return {median, robustSigma: 1.4826 * mad};
    }

    /** Coarse-grid cells that are strictly brighter than their 8 neighbours and exceed threshold. */
    private findCoarsePeaks(grid: CoarseGrid, threshold: number): Array<{coarseX: number; coarseY: number; value: number}> {
        const peaks: Array<{coarseX: number; coarseY: number; value: number}> = [];
        for (let y = 0; y < grid.height; y++) {
            for (let x = 0; x < grid.width; x++) {
                const index = y * grid.width + x;
                if (grid.counts[index] === 0) {
                    continue;
                }
                const value = grid.values[index];
                if (value < threshold) {
                    continue;
                }
                let isLocalMaximum = true;
                for (let deltaY = -1; deltaY <= 1 && isLocalMaximum; deltaY++) {
                    for (let deltaX = -1; deltaX <= 1; deltaX++) {
                        if (!deltaX && !deltaY) {
                            continue;
                        }
                        const neighborX = x + deltaX;
                        const neighborY = y + deltaY;
                        if (neighborX < 0 || neighborX >= grid.width || neighborY < 0 || neighborY >= grid.height) {
                            continue;
                        }
                        const neighborIndex = neighborY * grid.width + neighborX;
                        if (grid.counts[neighborIndex] > 0 && grid.values[neighborIndex] > value) {
                            isLocalMaximum = false;
                            break;
                        }
                    }
                }
                if (isLocalMaximum) {
                    peaks.push({coarseX: x, coarseY: y, value});
                }
            }
        }
        return peaks;
    }

    /**
     * Greedily keep only the strongest coarse peak within PEAK_MIN_SEPARATION_CELLS
     * of any other. A single bright/extended source's plateau or noisy wings can
     * otherwise register several "local maxima" (ties or near-ties are not
     * suppressed by findCoarsePeaks's strict neighbour comparison), each of which
     * would otherwise seed its own separate Gaussian fit for what is really one
     * physical object.
     */
    private suppressNearbyPeaks(peaks: Array<{coarseX: number; coarseY: number; value: number}>): Array<{coarseX: number; coarseY: number; value: number}> {
        const sorted = [...peaks].sort((a, b) => b.value - a.value);
        const kept: Array<{coarseX: number; coarseY: number; value: number}> = [];
        const minSeparationSquared = PEAK_MIN_SEPARATION_CELLS * PEAK_MIN_SEPARATION_CELLS;
        for (const candidate of sorted) {
            const isTooCloseToStrongerPeak = kept.some(existing => {
                const deltaX = existing.coarseX - candidate.coarseX;
                const deltaY = existing.coarseY - candidate.coarseY;
                return deltaX * deltaX + deltaY * deltaY < minSeparationSquared;
            });
            if (!isTooCloseToStrongerPeak) {
                kept.push(candidate);
            }
        }
        return kept;
    }

    /**
     * Refine one coarse peak into a full ellipse: locate the true full-resolution
     * peak pixel near the coarse block, grow a region outward from it (bounded
     * only by the image edges - i.e. the region's initial extent is the whole
     * image, not a small crop - and by where the signal falls under threshold),
     * then fit an elliptical 2D Gaussian to that region in log-intensity space.
     */
    private fitGaussianAtPeak(roi: RawRasterROI, peak: {coarseX: number; coarseY: number; value: number}, background: number, robustSigma: number, claimed: Uint8Array, sequenceId: number): SourceDetection | null {
        const centerSampleX = Math.min(roi.width - 1, Math.round((peak.coarseX + 0.5) * DOWNSAMPLE_FACTOR));
        const centerSampleY = Math.min(roi.height - 1, Math.round((peak.coarseY + 0.5) * DOWNSAMPLE_FACTOR));
        const seedHalfWindow = DOWNSAMPLE_FACTOR;
        const seedX0 = Math.max(0, centerSampleX - seedHalfWindow);
        const seedX1 = Math.min(roi.width - 1, centerSampleX + seedHalfWindow);
        const seedY0 = Math.max(0, centerSampleY - seedHalfWindow);
        const seedY1 = Math.min(roi.height - 1, centerSampleY + seedHalfWindow);

        // Locate the brightest unclaimed full-resolution pixel near the
        // coarse block; the coarse peak only pins down the block, not the
        // exact source center.
        let peakSampleX = -1;
        let peakSampleY = -1;
        let peakValue = -Infinity;
        for (let y = seedY0; y <= seedY1; y++) {
            for (let x = seedX0; x <= seedX1; x++) {
                const index = y * roi.width + x;
                if (claimed[index]) {
                    continue;
                }
                const value = roi.data[index];
                if (isValidSciencePixel(value) && value > peakValue) {
                    peakValue = value;
                    peakSampleX = x;
                    peakSampleY = y;
                }
            }
        }
        if (peakSampleX < 0 || claimed[peakSampleY * roi.width + peakSampleX]) {
            // The whole neighbourhood was already absorbed by an earlier peak.
            return null;
        }

        const minimumSignal = Math.max(GROWTH_SIGMA_THRESHOLD * robustSigma, 1e-9);
        const sampleScaleX = roi.imageWidth / roi.width;
        const sampleScaleY = roi.imageHeight / roi.height;

        // Region growing is bounded only by the ROI edges - i.e. every fit's
        // starting extent is the size of the whole visible image - and by
        // the pixels already claimed by a previous, stronger peak.
        const samples: RegionSample[] = [];
        const stack: number[] = [peakSampleY * roi.width + peakSampleX];
        claimed[peakSampleY * roi.width + peakSampleX] = 1;
        while (stack.length && samples.length < MAX_REGION_PIXELS) {
            const index = stack.pop()!;
            const x = index % roi.width;
            const y = Math.floor(index / roi.width);
            const rawValue = roi.data[index];
            if (isValidSciencePixel(rawValue)) {
                const signal = rawValue - background;
                if (signal > minimumSignal) {
                    samples.push({imageX: roi.xMin + x * sampleScaleX, imageY: roi.yMin + y * sampleScaleY, signal});
                    for (let deltaY = -1; deltaY <= 1; deltaY++) {
                        for (let deltaX = -1; deltaX <= 1; deltaX++) {
                            if (deltaX || deltaY) {
                                const neighborX = x + deltaX;
                                const neighborY = y + deltaY;
                                if (neighborX >= 0 && neighborX < roi.width && neighborY >= 0 && neighborY < roi.height) {
                                    const neighborIndex = neighborY * roi.width + neighborX;
                                    if (!claimed[neighborIndex]) {
                                        claimed[neighborIndex] = 1;
                                        stack.push(neighborIndex);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Preserve a significant connected island even when the six-parameter
        // conic cannot be solved. Previously these were exactly the irregular
        // sources that disappeared before the overlay could give them a
        // different visual treatment.
        if (samples.length < MIN_REGION_SAMPLES) {
            return this.createNonGaussianDetection(roi, samples, peakValue - background, sequenceId, sampleScaleX, sampleScaleY);
        }

        const fit = this.fitLogGaussian(samples);
        if (!fit) {
            return this.createNonGaussianDetection(roi, samples, peakValue - background, sequenceId, sampleScaleX, sampleScaleY);
        }
        const {centerX, centerY, sigmaMajor, sigmaMinor, angle, amplitude} = fit;
        // Convert the minimum full major-axis length to a minimum sigma, then
        // scale by the current mip so sub-mip-pixel "detail" isn't reported
        // as a real size at lower zoom levels.
        const minimumSigmaImage = (MIN_MAJOR_AXIS_IMAGE_PX / 2 / FWHM_SIGMA_FACTOR) * Math.max(sampleScaleX, sampleScaleY);
        if (!Number.isFinite(sigmaMajor) || !Number.isFinite(sigmaMinor) || sigmaMajor < minimumSigmaImage || amplitude <= 0) {
            return this.createNonGaussianDetection(roi, samples, peakValue - background, sequenceId, sampleScaleX, sampleScaleY);
        }

        const radiusMajor = sigmaMajor * FWHM_SIGMA_FACTOR;
        const radiusMinor = sigmaMinor * FWHM_SIGMA_FACTOR;
        const totalFlux = 2 * Math.PI * amplitude * sigmaMajor * sigmaMinor;
        // Confidence is deliberately brightness-independent: every sample's
        // signal is normalized to 0-1 by the fitted peak amplitude, and the
        // model's own normalized Gaussian profile is compared against it.
        // A faint-but-clean single source can score as high as a bright one;
        // a bright blob that is actually several merged sources scores low
        // because its normalized shape does not match a single Gaussian.
        const confidence = this.computeShapeConfidence(samples, centerX, centerY, sigmaMajor, sigmaMinor, angle, amplitude);

        if (confidence < ELLIPTICAL_CONFIDENCE_THRESHOLD) {
            return this.createNonGaussianDetection(roi, samples, peakValue - background, sequenceId, sampleScaleX, sampleScaleY, confidence);
        }

        return {
            id: `gaussian:${roi.xMin}:${roi.yMin}:${sequenceId}`,
            classId: 0,
            className: GAUSSIAN_CLASS_NAME,
            rawConfidence: confidence,
            calibratedRawConfidence: confidence,
            confidence,
            bboxPx: [centerX - radiusMajor, centerY - radiusMajor, radiusMajor * 2, radiusMajor * 2],
            ellipsePx: [centerX, centerY, radiusMajor, radiusMinor, angle],
            totalFlux,
            peakFlux: amplitude
        };
    }

    /**
     * Describe a detected island without pretending it has a trustworthy
     * Gaussian ellipse. The bounding geometry encloses every connected sample;
     * the overlay renders this class as an orange dashed box.
     */
    private createNonGaussianDetection(roi: RawRasterROI, samples: RegionSample[], peakFlux: number, sequenceId: number, sampleScaleX: number, sampleScaleY: number, fitConfidence = 0): SourceDetection | null {
        if (samples.length === 0 || !Number.isFinite(peakFlux) || peakFlux <= 0) {
            return null;
        }

        let xMin = Infinity;
        let xMax = -Infinity;
        let yMin = Infinity;
        let yMax = -Infinity;
        let totalFlux = 0;
        for (const sample of samples) {
            xMin = Math.min(xMin, sample.imageX - sampleScaleX / 2);
            xMax = Math.max(xMax, sample.imageX + sampleScaleX / 2);
            yMin = Math.min(yMin, sample.imageY - sampleScaleY / 2);
            yMax = Math.max(yMax, sample.imageY + sampleScaleY / 2);
            totalFlux += sample.signal * sampleScaleX * sampleScaleY;
        }

        const width = xMax - xMin;
        const height = yMax - yMin;
        if (Math.max(width, height) < MIN_MAJOR_AXIS_IMAGE_PX * Math.max(sampleScaleX, sampleScaleY)) {
            return null;
        }

        const centerX = (xMin + xMax) / 2;
        const centerY = (yMin + yMax) / 2;
        return {
            id: `non-gaussian:${roi.xMin}:${roi.yMin}:${sequenceId}`,
            classId: 1,
            className: NON_GAUSSIAN_CLASS_NAME,
            rawConfidence: fitConfidence,
            calibratedRawConfidence: fitConfidence,
            confidence: fitConfidence,
            bboxPx: [xMin, yMin, width, height],
            ellipsePx: [centerX, centerY, width / 2, height / 2, 0],
            totalFlux,
            peakFlux
        };
    }

    /**
     * Brightness-independent goodness-of-fit: every sample's signal is
     * normalized to 0-1 by the fitted peak amplitude, likewise for the
     * model's predicted Gaussian value at that pixel, and the two
     * normalized profiles are compared via the coefficient of determination
     * (R^2). A clean, single Gaussian blob - faint or bright - scores near
     * 1; a region that is actually multiple merged sources, or otherwise
     * doesn't look like one Gaussian, scores low regardless of how bright
     * it is.
     */
    private computeShapeConfidence(samples: RegionSample[], centerX: number, centerY: number, sigmaMajor: number, sigmaMinor: number, angleDegrees: number, amplitude: number): number {
        if (amplitude <= 0 || samples.length === 0) {
            return 0;
        }
        const angle = angleDegrees * (Math.PI / 180);
        const cosAngle = Math.cos(angle);
        const sinAngle = Math.sin(angle);
        const varianceMajor = 2 * sigmaMajor * sigmaMajor;
        const varianceMinor = 2 * sigmaMinor * sigmaMinor;

        let meanNormalizedObserved = 0;
        const normalizedObserved = new Array<number>(samples.length);
        const normalizedPredicted = new Array<number>(samples.length);
        for (let index = 0; index < samples.length; index++) {
            const sample = samples[index];
            const deltaX = sample.imageX - centerX;
            const deltaY = sample.imageY - centerY;
            const majorAxisOffset = deltaX * cosAngle + deltaY * sinAngle;
            const minorAxisOffset = -deltaX * sinAngle + deltaY * cosAngle;
            const observed = sample.signal / amplitude;
            const predicted = Math.exp(-((majorAxisOffset * majorAxisOffset) / varianceMajor + (minorAxisOffset * minorAxisOffset) / varianceMinor));
            normalizedObserved[index] = observed;
            normalizedPredicted[index] = predicted;
            meanNormalizedObserved += observed;
        }
        meanNormalizedObserved /= samples.length;

        let sumSquaredResidual = 0;
        let sumSquaredTotal = 0;
        for (let index = 0; index < samples.length; index++) {
            const residual = normalizedObserved[index] - normalizedPredicted[index];
            sumSquaredResidual += residual * residual;
            const deviation = normalizedObserved[index] - meanNormalizedObserved;
            sumSquaredTotal += deviation * deviation;
        }
        if (sumSquaredTotal <= 1e-12) {
            // Every sample normalizes to (almost) the same value: a flat
            // plateau is not distinguishable from noise in shape terms.
            return 0;
        }
        const rSquared = 1 - sumSquaredResidual / sumSquaredTotal;
        return Math.max(0, Math.min(1, rSquared));
    }

    /**
     * Closed-form elliptical 2D Gaussian fit performed in log-intensity
     * space (a 2D generalization of Caruana's method): ln(signal) is a
     * quadratic function of (x, y) for any 2D Gaussian, so its 6
     * coefficients [c0..c5] can be solved directly by weighted linear
     * least squares instead of an iterative non-linear solver.
     */
    private fitLogGaussian(samples: RegionSample[]): {centerX: number; centerY: number; sigmaMajor: number; sigmaMinor: number; angle: number; amplitude: number} | null {
        // Recenter coordinates on the sample centroid purely for numerical
        // conditioning of the polynomial basis; the fitted center is
        // translated back to image coordinates afterwards.
        let meanX = 0;
        let meanY = 0;
        for (const sample of samples) {
            meanX += sample.imageX;
            meanY += sample.imageY;
        }
        meanX /= samples.length;
        meanY /= samples.length;

        const normalMatrix: number[][] = Array.from({length: 6}, () => new Array<number>(6).fill(0));
        const normalVector = new Array<number>(6).fill(0);
        for (const sample of samples) {
            const x = sample.imageX - meanX;
            const y = sample.imageY - meanY;
            const basis = [1, x, y, x * x, y * y, x * y];
            const target = Math.log(sample.signal);
            // Caruana weighting: emphasize brighter pixels, which dominate
            // the true peak/shape and are less affected by background noise.
            const weight = sample.signal * sample.signal;
            for (let row = 0; row < 6; row++) {
                normalVector[row] += weight * basis[row] * target;
                for (let column = 0; column < 6; column++) {
                    normalMatrix[row][column] += weight * basis[row] * basis[column];
                }
            }
        }

        const coefficients = this.solveLinearSystem(normalMatrix, normalVector);
        if (!coefficients) {
            return null;
        }
        const [c0, c1, c2, c3, c4, c5] = coefficients as LogFitCoefficients;

        // ln(I) = c0 + c1 x + c2 y + c3 x^2 + c4 y^2 + c5 xy
        //       = ln(A) - [p (x-x0)^2 + q (y-y0)^2 + r (x-x0)(y-y0)]
        const p = -c3;
        const q = -c4;
        const r = -c5;
        // Both quadratic terms must curve downward from the peak for this
        // to be a valid (concave, decaying) Gaussian rather than a saddle
        // or diverging surface.
        const determinant = 4 * p * q - r * r;
        if (p <= 0 || q <= 0 || determinant <= 0) {
            return null;
        }
        const centerXRelative = (2 * q * c1 - r * c2) / determinant;
        const centerYRelative = (2 * p * c2 - r * c1) / determinant;
        const logAmplitude = c0 + p * centerXRelative * centerXRelative + q * centerYRelative * centerYRelative + r * centerXRelative * centerYRelative;

        // Eigen-decompose the symmetric curvature matrix [[p, r/2], [r/2, q]]
        // to get the ellipse's principal axes and orientation. The
        // eigenvector for the smaller eigenvalue (the shallower curvature)
        // points along the major axis.
        const traceHalf = (p + q) / 2;
        const eigenGap = Math.sqrt(Math.max(0, ((p - q) / 2) ** 2 + (r / 2) ** 2));
        const eigenvalueLarge = traceHalf + eigenGap; // narrower axis (minor)
        const eigenvalueSmall = traceHalf - eigenGap; // wider axis (major)
        if (eigenvalueSmall <= 0) {
            return null;
        }
        const sigmaMajor = 1 / Math.sqrt(2 * eigenvalueSmall);
        const sigmaMinor = 1 / Math.sqrt(2 * eigenvalueLarge);
        let majorAxisX: number;
        let majorAxisY: number;
        if (Math.abs(r) > 1e-9) {
            majorAxisX = r / 2;
            majorAxisY = eigenvalueSmall - p;
        } else if (p <= q) {
            majorAxisX = 1;
            majorAxisY = 0;
        } else {
            majorAxisX = 0;
            majorAxisY = 1;
        }
        const angle = Math.atan2(majorAxisY, majorAxisX) * (180 / Math.PI);

        return {
            centerX: centerXRelative + meanX,
            centerY: centerYRelative + meanY,
            sigmaMajor,
            sigmaMinor,
            angle,
            amplitude: Math.exp(logAmplitude)
        };
    }

    /** Solve a small dense linear system via Gaussian elimination with partial pivoting. */
    private solveLinearSystem(matrix: number[][], vector: number[]): number[] | null {
        const size = vector.length;
        const augmented = matrix.map((row, index) => [...row, vector[index]]);
        for (let column = 0; column < size; column++) {
            let pivotRow = column;
            let pivotValue = Math.abs(augmented[column][column]);
            for (let row = column + 1; row < size; row++) {
                const value = Math.abs(augmented[row][column]);
                if (value > pivotValue) {
                    pivotValue = value;
                    pivotRow = row;
                }
            }
            if (pivotValue < 1e-12) {
                return null;
            }
            if (pivotRow !== column) {
                [augmented[column], augmented[pivotRow]] = [augmented[pivotRow], augmented[column]];
            }
            const pivot = augmented[column][column];
            for (let row = column + 1; row < size; row++) {
                const factor = augmented[row][column] / pivot;
                if (factor === 0) {
                    continue;
                }
                for (let k = column; k <= size; k++) {
                    augmented[row][k] -= factor * augmented[column][k];
                }
            }
        }
        const solution = new Array<number>(size).fill(0);
        for (let row = size - 1; row >= 0; row--) {
            let sum = augmented[row][size];
            for (let column = row + 1; column < size; column++) {
                sum -= augmented[row][column] * solution[column];
            }
            solution[row] = sum / augmented[row][row];
        }
        return solution;
    }

    /** Collapse repeated fits of the same physical source, kept as a safety net alongside the shared claimed mask. */
    private suppressOverlapping(detections: SourceDetection[]): SourceDetection[] {
        const sorted = [...detections].sort((a, b) => b.peakFlux - a.peakFlux);
        const kept: SourceDetection[] = [];
        for (const detection of sorted) {
            const [centerX, centerY] = detection.ellipsePx;
            const isDuplicate = kept.some(
                existing =>
                    this.intersectionOverUnion(existing.bboxPx, detection.bboxPx) > OVERLAP_IOU_THRESHOLD ||
                    // A weaker fit whose center falls inside a stronger, already-kept
                    // ellipse is almost always wing/noise structure on that same
                    // source rather than a distinct object - catch this even when
                    // the two ellipses differ enough in size that their bounding-box
                    // IoU alone would stay under OVERLAP_IOU_THRESHOLD.
                    this.ellipseContainsPoint(existing.ellipsePx, centerX, centerY)
            );
            if (!isDuplicate) {
                kept.push(detection);
            }
        }
        return kept;
    }

    private ellipseContainsPoint(ellipse: SourceDetection["ellipsePx"], pointX: number, pointY: number): boolean {
        const [centerX, centerY, radiusX, radiusY, angleDegrees] = ellipse;
        const angle = angleDegrees * (Math.PI / 180);
        const cosAngle = Math.cos(angle);
        const sinAngle = Math.sin(angle);
        const deltaX = pointX - centerX;
        const deltaY = pointY - centerY;
        const rotatedX = deltaX * cosAngle + deltaY * sinAngle;
        const rotatedY = -deltaX * sinAngle + deltaY * cosAngle;
        const normalizedX = rotatedX / Math.max(radiusX, 1e-6);
        const normalizedY = rotatedY / Math.max(radiusY, 1e-6);
        return normalizedX * normalizedX + normalizedY * normalizedY <= 1;
    }

    private intersectionOverUnion(a: SourceDetection["bboxPx"], b: SourceDetection["bboxPx"]): number {
        const left = Math.max(a[0], b[0]);
        const bottom = Math.max(a[1], b[1]);
        const right = Math.min(a[0] + a[2], b[0] + b[2]);
        const top = Math.min(a[1] + a[3], b[1] + b[3]);
        const intersection = Math.max(0, right - left) * Math.max(0, top - bottom);
        const union = a[2] * a[3] + b[2] * b[3] - intersection;
        return union > 0 ? intersection / union : 0;
    }

    private trimCache() {
        while (this.resultCache.size > 32) {
            const oldestKey = this.resultCache.keys().next().value;
            if (oldestKey === undefined) {
                break;
            }
            this.resultCache.delete(oldestKey);
        }
    }
}
