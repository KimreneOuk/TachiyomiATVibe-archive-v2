// Robust buffered SSE parser for StreamingResponse: split chunks, multiline
// data, UTF-8 multi-byte sequences, CRLF/LF endings, late-event validation.
// Terminal vs per-page failure: the server's stream-fatal event is
// "❌ Error: …"; per-page retries emit "❌ Error en …" and the batch
// continues. A structured terminal_error flag (newer backends) supersedes.
export function isTerminalSseError(data) {
  if (data?.terminal_error === true) return true;
  if (data?.terminal_error === false) return false;
  const status = data?.status;
  if (typeof status !== 'string' || !status.includes('❌')) return false;
  return !status.startsWith('❌ Error en');
}

export async function readSseStream(response, onEvent, { signal, runToken, isCurrentRun } = {}) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder('utf-8');
  let buffer = '';

  const dispatchEventBlock = (block) => {
    if (!block.trim()) return;
    if (isCurrentRun && !isCurrentRun(runToken)) return;

    const lines = block.replace(/\r\n/g, '\n').replace(/\r/g, '\n').split('\n');
    const dataLines = [];

    for (const line of lines) {
      if (line.startsWith(':')) {
        continue; // SSE comment / keep-alive
      }
      if (line.startsWith('data:')) {
        const content = line.startsWith('data: ') ? line.slice(6) : line.slice(5);
        dataLines.push(content);
      }
    }

    if (dataLines.length > 0) {
      const payloadText = dataLines.join('\n');
      try {
        const parsed = JSON.parse(payloadText);
        onEvent(parsed);
      } catch (err) {
        console.error('Error parsing SSE event payload JSON:', err, payloadText);
      }
    }
  };

  try {
    while (true) {
      if (signal?.aborted) {
        reader.cancel();
        break;
      }

      const { value, done } = await reader.read();
      if (done) {
        buffer += decoder.decode();
        break;
      }

      buffer += decoder.decode(value, { stream: true });

      let boundaryMatch;
      while ((boundaryMatch = buffer.match(/\r?\n\r?\n/)) !== null) {
        const boundaryIndex = boundaryMatch.index;
        const delimiterLength = boundaryMatch[0].length;
        const eventBlock = buffer.slice(0, boundaryIndex);
        buffer = buffer.slice(boundaryIndex + delimiterLength);

        dispatchEventBlock(eventBlock);
      }
    }

    if (buffer.trim()) {
      dispatchEventBlock(buffer.trim());
    }
  } finally {
    reader.releaseLock();
  }
}
