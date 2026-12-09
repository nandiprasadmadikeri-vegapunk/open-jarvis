// The rest of the Jarvis look on the terminal: the working line, the line that closes a
// turn, and a Jarvis segment added to the person's own status line. Claude Code's $.theme draws nothing on a
// terminal, so the look is what these render hooks draw. Messages and code blocks keep Claude Code's own look.
import type { Register } from 'claude-code'

import type { JarvisState } from '../types'
import { readHudView, registerChrome } from './chrome'
import { LABEL } from './hud'
import { CYAN, GOLD, hex } from './ring'

const SPINNER: Record<string, string> = {
  thinking: 'Considering', requesting: 'Calibrating', responding: 'Composing',
  'tool-input': 'Preparing', 'tool-use': 'Working on it',
}

/** `#rrggbb` text in 24-bit SGR, for the status line's text (the one prop that may hold escapes). */
export function sgr(color: string, text: string): string {
  const n = parseInt(color.slice(1), 16)
  return `\x1b[38;2;${(n >> 16) & 255};${(n >> 8) & 255};${n & 255}m${text}\x1b[0m`
}

export function statusSegment(state: JarvisState, connected: boolean): string {
  return `${sgr(GOLD, '◈ JARVIS')} ${connected ? sgr(hex(state), `● ${LABEL[state].toLowerCase()}`) : sgr('#ff3b4e', '○ offline')}`
}

export function registerTheme(on: Parameters<Register>[0], active: () => boolean): void {
  // The rest of full-terminal Jarvis mode: boot panel, reply labels, operation headers, notices.
  registerChrome(on, active)
  on('ui.render', { component: 'Spinner' }, async ($, e, next) => {
    if (!active() || e.props.message !== null || !('mode' in e.props)) return next(e)
    return next({ ...e, props: { ...e.props, word: SPINNER[e.props.mode] ?? e.props.word } })
  })

  on('ui.render', { component: 'TurnDuration' }, async ($, e, next) =>
    active() ? next({ ...e, props: { ...e.props, word: 'Completed' } }) : next(e))

  // The person's own prompts: a gold ❯ (or 🎙 for a voice prompt) and bright text. Long pastes, background
  // tasks and messages from other agents keep the engine's row (it folds long text; ours would not).
  on('ui.render', { component: 'UserMessage' }, async ($, e, next) => {
    const p = e.props
    if (!active() || p.task !== undefined || p.from !== undefined || p.text.length > 1500) return next(e)
    const { Box, Text } = $.ui.resolve(e)
    const voice = p.text.trimStart().startsWith('🎙')
    return (
      <Box flexDirection="row" columnGap={1} marginTop={1}>
        <Text bold color={voice ? CYAN : GOLD}>{voice ? '🎙' : '❯'}</Text>
        <Text color="#eaf6fb" wrap="wrap">{voice ? p.text.trimStart().slice(2).trimStart() : p.text}</Text>
      </Box>
    )
  })

  // Code blocks: a gold label above; the code itself is the engine's, so copying stays clean.
  on('ui.render', { component: 'CodeBlock' }, async ($, e, next) => {
    if (!active()) return next(e)
    const { Box, Text } = $.ui.resolve(e)
    return (
      <Box flexDirection="column">
        <Text color={GOLD} dimColor>◈ {e.props.language === '' ? 'code' : e.props.language}</Text>
        {await next(e)}
      </Box>
    )
  })

  on('ui.render', { component: 'PromptHint' }, async ($, e, next) => {
    if (!active() || e.props.isWorking) return next(e)
    const { features } = await readHudView($)
    const has = (id: string) => features.some(f => f.id === id && f.enabled)
    const hint = has('always_listen') ? 'just speak' : has('wake_word') ? 'say “Hey Jarvis”' : 'Jarvis ready'
    return next({ ...e, props: { ...e.props, tail: `${e.props.tail ?? ''}  ◈ ${hint}` } })
  })

  on('ui.render', { component: 'StatusLine' }, async ($, e, next) => {
    if (!active() || e.props.isManaged) return next(e)
    const st = await readHudView($) // subscribed, so the segment follows the state instead of going stale
    const mine = statusSegment(st.state, st.connected)
    const text = e.props.text === null || e.props.text === '' ? mine : `${e.props.text}  ${mine}`
    return next({ ...e, props: { ...e.props, text } })
  })
}
