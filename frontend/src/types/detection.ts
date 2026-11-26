export type AllowedVerdict = 'flagged' | 'not_flagged' | 'cannot_assess';

export interface ReliabilityChecks {
  face_tracking_ok?: boolean;
  speech_duration_ok?: boolean;
  audio_track_present?: boolean;
  transcript_non_empty?: boolean;
}

export interface PerModalityScores {
  audio_p_fake?: number | null;
  video_p_fake?: number | null;
  text_p_fake?: number | null;
}

export interface RealAnalysisResult {
  id: string;
  fileName: string;
  fileSize: number;
  uploadedAt: string;
  verdict: AllowedVerdict;
  displayLabel: 'Flagged for review' | 'Not flagged' | 'Cannot assess';
  reasons: string[];
  p_fake?: number; // Only present if returned by model
  per_modality_scores?: PerModalityScores;
  reliability?: ReliabilityChecks;
  transcript?: string;
  transcript_segments?: any[];
  features?: Record<string, number>;
  feature_vector?: number[];
  timings_s?: Record<string, number>;
  model_version?: string;
  disclaimer: string;
  rawJson: any;
}
