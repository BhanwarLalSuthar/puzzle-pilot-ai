export const maxBytes = 8 * 1024 * 1024
export type Raster = { width: number; height: number; data: Uint8ClampedArray }

export function dimensions(width: number, height: number) {
  if (![width,height].every(x => Number.isInteger(x) && x > 0 && x <= 4096) ||
      width * height > 8_000_000) throw Error('Invalid or excessive image dimensions')
  return { width, height }
}

/** Bound allocation before handing encoded bytes to Chrome. */
export function header(bytes: ArrayBuffer) {
  if (!(bytes instanceof ArrayBuffer) || !bytes.byteLength || bytes.byteLength > maxBytes)
    throw Error('Expected 1 byte to 8 MiB')
  const b = new Uint8Array(bytes), view = new DataView(bytes)
  const at = (offset: number, ...signature: number[]) => signature.every((x,i) => b[offset+i] === x)
  if (b.length >= 45 && at(0,137,80,78,71,13,10,26,10,0,0,0,13,73,72,68,82) &&
      at(b.length-12,0,0,0,0,73,69,78,68,174,66,96,130)) {
    return dimensions(view.getUint32(16),view.getUint32(20))
  }
  if (at(0,255,216,255) && at(b.length-2,255,217)) {
    let i = 2
    while (b[i] === 255) {
      while (b[i] === 255) i++
      const marker = b[i++]
      if ([0,216,217,218].includes(marker) || i+2 > b.length) break
      const length = view.getUint16(i)
      if (length < 2 || i+length > b.length) break
      if ([192,193,194].includes(marker) && length >= 8)
        return dimensions(view.getUint16(i+5),view.getUint16(i+3))
      i += length
    }
  }
  throw Error('Expected a complete PNG or JPEG')
}

export async function decode(bytes: ArrayBuffer): Promise<ImageData> {
  const { width, height } = header(bytes)
  const bitmap = await createImageBitmap(new Blob([bytes]))
  try {
    if (bitmap.width !== width || bitmap.height !== height) throw Error('Unexpected decoded size')
    const canvas = new OffscreenCanvas(width,height)
    try {
      const ctx = canvas.getContext('2d', { willReadFrequently: true })
      if (!ctx) throw Error('Unavailable 2D canvas')
      ctx.drawImage(bitmap,0,0)
      return ctx.getImageData(0,0,width,height)
    } finally { canvas.width = canvas.height = 0 }
  } finally { bitmap.close() }
}
