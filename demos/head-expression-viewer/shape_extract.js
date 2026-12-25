const EXTRACTOR_MAGIC = "SHPWEXT1";

function qimExtract(value, delta) {
  const period = ((value % delta) + delta) % delta;
  const dist0 = Math.min(period, delta - period);
  const dist1 = Math.abs(period - delta / 2);
  return dist1 < dist0 ? 1 : 0;
}

function bitsToBytes(bits) {
  const bytes = [];
  for (let i = 0; i + 7 < bits.length; i += 8) {
    let value = 0;
    for (let j = 0; j < 8; j += 1) {
      value = (value << 1) | bits[i + j];
    }
    bytes.push(value);
  }
  return Uint8Array.from(bytes);
}

function crc16(bytes) {
  let crc = 0xffff;
  for (const byte of bytes) {
    crc ^= byte << 8;
    for (let i = 0; i < 8; i += 1) {
      crc = crc & 0x8000 ? ((crc << 1) ^ 0x1021) & 0xffff : (crc << 1) & 0xffff;
    }
  }
  return crc;
}

function decodePayload(bytes) {
  const magic = [0x47, 0x4e, 0x4d, 0x57];
  if (bytes.length < 8) {
    throw new Error("未找到完整水印头");
  }
  if (
    bytes[0] !== magic[0] ||
    bytes[1] !== magic[1] ||
    bytes[2] !== magic[2] ||
    bytes[3] !== magic[3]
  ) {
    throw new Error("未从身份参数中检测到水印");
  }
  if (bytes[4] !== 1) {
    throw new Error(`不支持的水印版本 ${bytes[4]}`);
  }
  const length = bytes[5];
  const end = 6 + length;
  if (bytes.length < end + 2) {
    throw new Error("水印数据被截断");
  }
  const body = bytes.subarray(0, end);
  const expected = (bytes[end] << 8) | bytes[end + 1];
  if (crc16(body) !== expected) {
    throw new Error("水印校验失败");
  }
  return new TextDecoder().decode(bytes.subarray(6, end));
}

export function parseExtractor(buffer) {
  const magic = String.fromCharCode(...new Uint8Array(buffer, 0, 8));
  if (magic !== EXTRACTOR_MAGIC) {
    throw new Error(`提取器格式不正确: ${magic}`);
  }
  const view = new DataView(buffer);
  const fitCount = view.getUint32(8, true);
  const identityDim = view.getUint32(12, true);
  const expressionCount = view.getUint32(16, true);
  const delta = view.getFloat32(20, true);
  const textBits = view.getUint32(24, true);
  let offset = 28;
  const fitIndices = new Uint32Array(buffer, offset, fitCount);
  offset += fitCount * 4;
  const template = new Float32Array(buffer, offset, fitCount * 3);
  offset += fitCount * 12;
  const projector = new Float32Array(buffer, offset, identityDim * fitCount * 3);
  offset += identityDim * fitCount * 12;
  const expressionDeltas = [];
  for (let i = 0; i < expressionCount; i += 1) {
    expressionDeltas.push(new Float32Array(buffer, offset, fitCount * 3));
    offset += fitCount * 12;
  }
  return {
    fitCount,
    identityDim,
    expressionCount,
    delta,
    textBits,
    fitIndices,
    template,
    projector,
    expressionDeltas,
  };
}

function recoverIdentity(extractor, positions, expressionIndex) {
  const { fitCount, identityDim, fitIndices, template, projector, expressionDeltas } =
    extractor;
  const delta = expressionDeltas[expressionIndex];
  const offset = new Float32Array(fitCount * 3);
  for (let i = 0; i < fitCount; i += 1) {
    const vertex = fitIndices[i];
    for (let axis = 0; axis < 3; axis += 1) {
      offset[i * 3 + axis] =
        positions[vertex * 3 + axis] - delta[i * 3 + axis] - template[i * 3 + axis];
    }
  }
  const identity = new Float32Array(identityDim);
  const width = fitCount * 3;
  for (let row = 0; row < identityDim; row += 1) {
    let sum = 0;
    const base = row * width;
    for (let col = 0; col < width; col += 1) {
      sum += projector[base + col] * offset[col];
    }
    identity[row] = sum;
  }
  return identity;
}

function decodeIdentity(extractor, identity) {
  const bits = [];
  for (let i = 0; i < extractor.textBits; i += 1) {
    bits.push(qimExtract(identity[i], extractor.delta));
  }
  return decodePayload(bitsToBytes(bits));
}

export function extractShapeWatermark(extractor, positions, expressionIndex) {
  if (positions.length < 3) {
    throw new Error("网格顶点不足，无法拟合身份参数");
  }
  const tryIndex = (index) => {
    const identity = recoverIdentity(extractor, positions, index);
    return decodeIdentity(extractor, identity);
  };
  if (expressionIndex != null) {
    try {
      return {
        text: tryIndex(expressionIndex),
        expressionIndex,
      };
    } catch (error) {
      const reasons = [`当前表情拟合失败：${error.message || error}`];
      for (let i = 0; i < extractor.expressionCount; i += 1) {
        if (i === expressionIndex) {
          continue;
        }
        try {
          return {
            text: tryIndex(i),
            expressionIndex: i,
            recoveredAfterFallback: true,
          };
        } catch (fallbackError) {
          reasons.push(`表情 ${i}：${fallbackError.message || fallbackError}`);
        }
      }
      throw new Error(reasons.join("；"));
    }
  }
  const reasons = [];
  for (let i = 0; i < extractor.expressionCount; i += 1) {
    try {
      return { text: tryIndex(i), expressionIndex: i };
    } catch (error) {
      reasons.push(`表情 ${i}：${error.message || error}`);
    }
  }
  throw new Error(`无法从网格拟合出身份水印。${reasons.join("；")}`);
}
