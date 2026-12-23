let failures = 0

/** One line per check; the run fails when any of them did. */
export function check(name: string, condition: boolean, detail?: string): void {
  if (condition) {
    console.log(`  ok   ${name}`)
  } else {
    failures++
    console.log(`  FAIL ${name}${detail ? ` — ${detail}` : ''}`)
  }
}

export function failureCount(): number {
  return failures
}
