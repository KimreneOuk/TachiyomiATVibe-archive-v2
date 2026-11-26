// Classifies a non-OK /api/generate admission: 400 is a preflight refusal,
// 409 is the single-flight conflict. The server's message passes through
// verbatim either way — only the 400 label is client-added.
export function describeGenerateRejection(status, serverMessage) {
  if (status === 400) return `Preflight error: ${serverMessage}`;
  return serverMessage;
}
