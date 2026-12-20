export interface Memory {
  memory_id: number;
  text: string;
  metadata: Record<string, unknown>;
  tags: string[];
  expires_at: number | null;
  created_at: number;
  last_accessed_at: number | null;
  access_count: number;
  importance: number;
}

export interface MemoryListResponse {
  items: Memory[];
  total: number;
  limit: number;
  offset: number;
}

export interface Relationship {
  relationship_id: number;
  source_memory_id: number;
  target_memory_id: number;
  relationship_type: "related_to" | "supports" | "contradicts" | string;
  created_at: number;
}

export interface RelationshipListResponse {
  items: Relationship[];
  total: number;
}

export interface CreateMemoryInput {
  text: string;
  metadata?: Record<string, unknown>;
  tags?: string[];
  importance?: number;
}

export interface UpdateMemoryInput {
  text: string;
  metadata?: Record<string, unknown>;
  tags?: string[];
  importance?: number;
}
