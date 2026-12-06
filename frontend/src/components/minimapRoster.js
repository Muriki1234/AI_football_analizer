const TEAM_SIZE = 11;
const RECONNECT_SECONDS = 0.8;
const RESERVE_SECONDS = 3;
const RECONNECT_DISTANCE = 0.018;
const AMBIGUITY_MARGIN = 0.009;

// Numbered slots affect the minimap only. A recycled number never changes a raw track ID.
export function numberPitchFrames(frames, sampleIndices, fps, pitch, candidatesById = null) {
    const slots = [[], Array(TEAM_SIZE).fill(null), Array(TEAM_SIZE).fill(null)];
    return frames.map((frame, index) => {
        if (!frame) return null;
        const time = sampleIndices[index] / fps;
        const numbered = frame.map(dot => ({ ...dot }));
        for (const team of [1, 2]) {
            const teamSlots = slots[team];
            const visible = numbered.filter(dot => dot.t === team && !dot.tr
                && (!candidatesById || candidatesById.has(dot.id)));
            const used = new Set();
            const pending = [];
            const assign = (dot, slot) => {
                teamSlots[slot] = { ...dot, time };
                used.add(slot);
                dot.number = (team - 1) * TEAM_SIZE + slot + 1;
            };
            for (const dot of visible) {
                const slot = teamSlots.findIndex(old => old?.id === dot.id);
                if (slot >= 0 && !used.has(slot)) assign(dot, slot);
                else pending.push(dot);
            }

            const candidates = pending.map(dot => teamSlots.flatMap((old, slot) => {
                if (used.has(slot) || !old || time - old.time > RECONNECT_SECONDS) return [];
                const distance = Math.hypot((dot.x - old.x) / pitch.length, (dot.y - old.y) / pitch.width);
                return distance <= RECONNECT_DISTANCE + AMBIGUITY_MARGIN ? [{ slot, distance }] : [];
            }).sort((a, b) => a.distance - b.distance));
            candidates.forEach((options, i) => {
                const best = options[0];
                if (!best || best.distance > RECONNECT_DISTANCE || used.has(best.slot)) return;
                if (options[1]?.distance <= best.distance + AMBIGUITY_MARGIN) return;
                // An already visible teammate near the return makes proximity alone ambiguous.
                const nearTeammate = visible.some(other => other.id !== pending[i].id
                    && Math.hypot((other.x - pending[i].x) / pitch.length,
                        (other.y - pending[i].y) / pitch.width) <= RECONNECT_DISTANCE);
                const contested = candidates.some((others, j) => j !== i && others.some(
                    match => match.slot === best.slot && match.distance <= best.distance + AMBIGUITY_MARGIN,
                ));
                if (!nearTeammate && !contested) assign(pending[i], best.slot);
            });

            pending.forEach((dot, i) => {
                if (dot.number || candidates[i].length) return;
                let slot = teamSlots.indexOf(null);
                // Reuse an off-screen slot only once its reservation expires.
                if (slot < 0) slot = teamSlots.findIndex((old, j) => !used.has(j) && time - old.time > RESERVE_SECONDS);
                if (slot >= 0) assign(dot, slot);
            });
        }
        return numbered;
    });
}
