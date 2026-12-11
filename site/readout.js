// The sentence under the photo after an attack. was = guess before, best = guess after.
export function attackMessage(classes, label, was, best, eps) {
  const after = `After the attack (ε = ${eps}/255) the network says ${classes[best]}`;
  if (was === label)
    return best === label
      ? `After the attack (ε = ${eps}/255) the network still says ${classes[best]}: it held.`
      : `${after} instead of ${classes[label]}. No pixel moved by more than ${eps}/255.`;
  if (best === label) return `${after}, the right class: this noise happened to help.`;
  return best === was
    ? `The network was already wrong (it is a ${classes[label]}); ${after.charAt(0).toLowerCase() + after.slice(1)} still.`
    : `The network was already wrong (it said ${classes[was]}, it is a ${classes[label]}); ${after.charAt(0).toLowerCase() + after.slice(1)}.`;
}
