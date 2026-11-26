import { AllowedVerdict, RealAnalysisResult } from '../types/detection';

const API_ENDPOINT = 'http://localhost:8000/predict';

class DetectService {
  private cache: Map<string, RealAnalysisResult> = new Map();

  /**
   * Submit an MP4 video file to the local FastAPI analysis endpoint.
   * Never derives or invents scores from file properties.
   */
  async analyzeFile(file: File): Promise<RealAnalysisResult> {
    if (!file.name.toLowerCase().endsWith('.mp4')) {
      throw new Error('Unsupported format: The local analysis pipeline requires an MP4 video file.');
    }

    const formData = new FormData();
    formData.append('file', file);

    let response: Response;
    try {
      response = await fetch(API_ENDPOINT, {
        method: 'POST',
        body: formData,
      });
    } catch (networkError) {
      throw new Error(
        'Local analysis endpoint unreachable at http://localhost:8000/predict. Please start the local analysis service (run_api.bat) to analyze media.'
      );
    }

    if (!response.ok) {
      let errorDetail = `Analysis failed with status code ${response.status}.`;
      try {
        const errorJson = await response.json();
        if (errorJson.detail) {
          errorDetail = errorJson.detail;
        }
      } catch {
        // use default errorDetail
      }
      throw new Error(errorDetail);
    }

    const data = await response.json();

    // Map model verdict directly to allowed presentation labels
    let displayLabel: 'Flagged for review' | 'Not flagged' | 'Cannot assess';
    if (data.verdict === 'flagged') {
      displayLabel = 'Flagged for review';
    } else if (data.verdict === 'not_flagged') {
      displayLabel = 'Not flagged';
    } else {
      displayLabel = 'Cannot assess';
    }

    const id = 'scan-' + Date.now().toString(36) + '-' + Math.random().toString(36).substring(2, 6);

    const result: RealAnalysisResult = {
      id,
      fileName: file.name,
      fileSize: file.size,
      uploadedAt: new Date().toISOString(),
      verdict: (data.verdict as AllowedVerdict) || 'cannot_assess',
      displayLabel,
      reasons: Array.isArray(data.reasons) ? data.reasons : [],
      p_fake: typeof data.p_fake === 'number' ? data.p_fake : undefined,
      per_modality_scores: data.per_modality_scores,
      reliability: data.reliability,
      transcript: data.transcript,
      transcript_segments: data.transcript_segments,
      features: data.features,
      feature_vector: data.feature_vector,
      timings_s: data.timings_s,
      model_version: data.model_version,
      disclaimer: data.disclaimer || 'This shows what the model used, not what is true about this video. Not checked: audio-visual sync, generator identity, image-only edits, footage without a visible speaking face.',
      rawJson: data,
    };

    this.cache.set(id, result);

    try {
      sessionStorage.setItem('current_analysis_result', JSON.stringify(result));
    } catch {
      // ignore storage errors
    }

    return result;
  }

  async getResultById(id: string): Promise<RealAnalysisResult | null> {
    if (this.cache.has(id)) {
      return this.cache.get(id)!;
    }

    try {
      const stored = sessionStorage.getItem('current_analysis_result');
      if (stored) {
        const parsed = JSON.parse(stored) as RealAnalysisResult;
        if (parsed.id === id) {
          this.cache.set(id, parsed);
          return parsed;
        }
      }
    } catch {
      // ignore
    }

    return null;
  }
}

export const detectService = new DetectService();
