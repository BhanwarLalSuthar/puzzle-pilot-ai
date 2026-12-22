/** Xorshift32, one unsigned draw per live state, no draw at terminal. */
export function sampler(seed: number) {
  if (!Number.isInteger(seed) || seed < 1 || seed > 0xffffffff) throw Error('Expected a nonzero uint32')
  let x = seed
  return () => {
    x ^= x << 13
    x ^= x >>> 17
    x ^= x << 5
    return (x >>> 0) / 2**32
  }
}

export function policy(logits: Float32Array, mask: ArrayLike<number>, k = 3, draw?: () => number,
  temperature = 1) {
  if (!Number.isFinite(temperature) || temperature <= 0) throw Error('Invalid temperature')
  if (mask.length !== logits.length || !Number.isInteger(k) || k < 0) throw Error('Invalid policy inputs')
  const legal: number[] = []
  const probabilities = new Float64Array(mask.length)
  for (let i=0; i<mask.length; i++) {
    if (!Number.isFinite(logits[i]) || (mask[i] !== 0 && mask[i] !== 1)) throw Error('Invalid score or mask')
    if (mask[i]) legal.push(i)
  }
  const ranked = [...legal].sort((a,b) => logits[b] - logits[a] || a-b)
  const greedy = ranked[0] ?? -1
  let sum = 0, entropy = 0
  for (const i of legal) {
    probabilities[i] = Math.exp((logits[i] - logits[greedy]) / temperature)
    sum += probabilities[i]
  }
  for (const i of legal) {
    const p = probabilities[i] /= sum
    if (p > 0) entropy -= p * Math.log(p)
  }
  let action = greedy
  if (draw && legal.length) {
    let remaining = draw()
    if (!(remaining >= 0 && remaining < 1)) throw Error('Invalid random draw')
    for (const i of legal) {
      if (probabilities[i] > 0) action = i
      remaining -= probabilities[i]
      if (remaining < 0) break
    }
  }
  return { probabilities: Array.from(probabilities), entropy, greedy, action,
    selectedProbability: probabilities[action] ?? 0, top: ranked.slice(0,k) }
}
