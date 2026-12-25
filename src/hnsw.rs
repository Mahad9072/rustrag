//! HNSW (Hierarchical Navigable Small World) approximate nearest-neighbour
//! index, implemented from scratch following Malkov & Yashunin (2016).
//!
//! Idea in simple words: vectors are nodes in a graph, each linked to its
//! nearest neighbours. A few nodes also appear in sparse upper layers
//! (like express highways). Search starts on the top layer, greedily hops
//! towards the query, drops a layer, and repeats — reaching the true
//! neighbours in a handful of hops instead of scanning everything.
//!
//! Vectors are L2-normalized on insert, so cosine similarity is a dot
//! product and distance = 1 - dot.

use crate::rng::Rng;
use crate::{dot, normalize, Hit};
use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// Candidate ordered so BinaryHeap pops the *smallest* distance first.
#[derive(PartialEq)]
struct MinCand {
    dist: f32,
    id: usize,
}
impl Eq for MinCand {}
impl Ord for MinCand {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .dist
            .total_cmp(&self.dist)
            .then_with(|| other.id.cmp(&self.id))
    }
}
impl PartialOrd for MinCand {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Result ordered so BinaryHeap pops the *largest* distance first
/// (the worst of the current top-ef, which we may evict).
#[derive(PartialEq)]
struct MaxCand {
    dist: f32,
    id: usize,
}
impl Eq for MaxCand {}
impl Ord for MaxCand {
    fn cmp(&self, other: &Self) -> Ordering {
        self.dist
            .total_cmp(&other.dist)
            .then_with(|| self.id.cmp(&other.id))
    }
}
impl PartialOrd for MaxCand {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

struct Node {
    vector: Vec<f32>,
    /// neighbors[layer] = ids linked at that layer.
    neighbors: Vec<Vec<usize>>,
}

pub struct HnswIndex {
    nodes: Vec<Node>,
    entry_point: Option<usize>,
    max_level: usize,
    /// Max neighbours per node on layers > 0.
    m: usize,
    /// Max neighbours per node on layer 0 (denser, where search ends).
    m_max0: usize,
    ef_construction: usize,
    /// Level multiplier: level ~ floor(-ln(uniform) * ml).
    ml: f64,
    rng: Rng,
}

impl HnswIndex {
    /// `m` = graph degree (16 is a good default), `ef_construction` =
    /// build-time search width (higher = better graph, slower build).
    pub fn new(m: usize, ef_construction: usize, seed: u64) -> Self {
        HnswIndex {
            nodes: Vec::new(),
            entry_point: None,
            max_level: 0,
            m,
            m_max0: m * 2,
            ef_construction,
            ml: 1.0 / (m as f64).ln(),
            rng: Rng::new(seed),
        }
    }

    pub fn with_defaults(seed: u64) -> Self {
        Self::new(16, 100, seed)
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    fn random_level(&mut self) -> usize {
        let u = (self.rng.next_f32() as f64).max(1e-9);
        (-u.ln() * self.ml).floor() as usize
    }

    fn dist(&self, query: &[f32], id: usize) -> f32 {
        1.0 - dot(query, &self.nodes[id].vector)
    }

    fn dist_between(&self, a: usize, b: usize) -> f32 {
        1.0 - dot(&self.nodes[a].vector, &self.nodes[b].vector)
    }

    /// Beam search within one layer. Returns up to `ef` closest nodes,
    /// sorted by distance ascending.
    fn search_layer(
        &self,
        query: &[f32],
        entry_points: &[usize],
        ef: usize,
        layer: usize,
    ) -> Vec<(f32, usize)> {
        let mut visited = vec![false; self.nodes.len()];
        let mut candidates: BinaryHeap<MinCand> = BinaryHeap::new();
        let mut results: BinaryHeap<MaxCand> = BinaryHeap::new();

        for &ep in entry_points {
            if !visited[ep] {
                visited[ep] = true;
                let d = self.dist(query, ep);
                candidates.push(MinCand { dist: d, id: ep });
                results.push(MaxCand { dist: d, id: ep });
            }
        }

        while let Some(MinCand { dist: d, id }) = candidates.pop() {
            // Closest unexplored candidate is worse than the worst result
            // and the beam is full: nothing better can appear.
            if results.len() >= ef {
                if let Some(worst) = results.peek() {
                    if d > worst.dist {
                        break;
                    }
                }
            }
            if layer >= self.nodes[id].neighbors.len() {
                continue;
            }
            for &nb in &self.nodes[id].neighbors[layer] {
                if visited[nb] {
                    continue;
                }
                visited[nb] = true;
                let nd = self.dist(query, nb);
                let worst_dist = results.peek().map(|w| w.dist).unwrap_or(f32::INFINITY);
                if results.len() < ef || nd < worst_dist {
                    candidates.push(MinCand { dist: nd, id: nb });
                    results.push(MaxCand { dist: nd, id: nb });
                    if results.len() > ef {
                        results.pop();
                    }
                }
            }
        }

        let mut out: Vec<(f32, usize)> =
            results.into_iter().map(|c| (c.dist, c.id)).collect();
        out.sort_by(|a, b| a.0.total_cmp(&b.0));
        out
    }

    /// Insert a vector, returns its id.
    pub fn add(&mut self, mut vector: Vec<f32>) -> usize {
        normalize(&mut vector);
        let level = self.random_level();
        let id = self.nodes.len();
        self.nodes.push(Node {
            vector,
            neighbors: vec![Vec::new(); level + 1],
        });

        let Some(mut ep) = self.entry_point else {
            self.entry_point = Some(id);
            self.max_level = level;
            return id;
        };

        let query = self.nodes[id].vector.clone();

        // Phase 1: greedy descent through layers above the new node's level.
        for layer in (level + 1..=self.max_level).rev() {
            let found = self.search_layer(&query, &[ep], 1, layer);
            if let Some(&(_, best)) = found.first() {
                ep = best;
            }
        }

        // Phase 2: connect at each layer the new node participates in.
        let top = level.min(self.max_level);
        let mut entry_points = vec![ep];
        for layer in (0..=top).rev() {
            let found = self.search_layer(&query, &entry_points, self.ef_construction, layer);
            let max_conn = if layer == 0 { self.m_max0 } else { self.m };
            // Neighbour selection heuristic (Malkov & Yashunin, Alg. 4):
            // keep a candidate only if it is closer to the new node than
            // to any already-chosen neighbour. This spreads links in
            // different directions and makes the graph far more navigable
            // than simply taking the closest m.
            let mut chosen: Vec<usize> = Vec::new();
            for &(d, nid) in &found {
                if nid == id || chosen.len() >= self.m {
                    continue;
                }
                if chosen.iter().all(|&c| self.dist_between(nid, c) > d) {
                    chosen.push(nid);
                }
            }
            // If the heuristic was too strict, top up with closest remaining.
            if chosen.len() < self.m.min(found.len()) {
                for &(_, nid) in &found {
                    if nid != id && !chosen.contains(&nid) {
                        chosen.push(nid);
                        if chosen.len() >= self.m {
                            break;
                        }
                    }
                }
            }

            self.nodes[id].neighbors[layer] = chosen.clone();
            for &nb in &chosen {
                if layer < self.nodes[nb].neighbors.len()
                    && !self.nodes[nb].neighbors[layer].contains(&id)
                {
                    self.nodes[nb].neighbors[layer].push(id);
                    // Prune the neighbour's list back to max_conn closest.
                    if self.nodes[nb].neighbors[layer].len() > max_conn {
                        let list = std::mem::take(&mut self.nodes[nb].neighbors[layer]);
                        let mut scored: Vec<(f32, usize)> =
                            list.iter().map(|&a| (self.dist_between(nb, a), a)).collect();
                        scored.sort_by(|a, b| a.0.total_cmp(&b.0));
                        scored.truncate(max_conn);
                        self.nodes[nb].neighbors[layer] =
                            scored.into_iter().map(|(_, a)| a).collect();
                    }
                }
            }
            entry_points = found.iter().map(|&(_, nid)| nid).collect();
            if entry_points.is_empty() {
                entry_points = vec![ep];
            }
        }

        if level > self.max_level {
            self.max_level = level;
            self.entry_point = Some(id);
        }
        id
    }

    /// Approximate top-`k` search. `ef_search` is the beam width at
    /// layer 0: higher = better recall, slower. 64–128 is a good range.
    pub fn search(&self, query: &[f32], k: usize, ef_search: usize) -> Vec<Hit> {
        let Some(mut ep) = self.entry_point else {
            return Vec::new();
        };
        let mut q = query.to_vec();
        normalize(&mut q);

        for layer in (1..=self.max_level).rev() {
            let found = self.search_layer(&q, &[ep], 1, layer);
            if let Some(&(_, best)) = found.first() {
                ep = best;
            }
        }
        let ef = ef_search.max(k);
        self.search_layer(&q, &[ep], ef, 0)
            .into_iter()
            .take(k)
            .map(|(dist, id)| Hit {
                id,
                score: 1.0 - dist,
            })
            .collect()
    }
}
