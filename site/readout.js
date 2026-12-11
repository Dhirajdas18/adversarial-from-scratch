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

// After a targeted attack: did the network end up saying the aimed-at class?
// label = true class, was = guess before the attack, best = guess after.
export function targetMessage(classes, label, was, target, best, prob, eps, method) {
  const pct = `${(100 * prob).toFixed(0)}%`, aim = `${method} aimed at ${classes[target]} (ε = ${eps}/255)`;
  if (target === label)
    return `${classes[target]} is this photo's true class: aim at another class to attack it.`;
  if (was === target)
    return `The network already said ${classes[target]} before any noise; after ${method} it says ${classes[best]} (${pct}).`;
  return best === target
    ? `${aim}: the network now says ${classes[target]}, ${pct} sure.`
    : `${aim} did not get there: the network says ${classes[best]} (${pct}).`;
}
