// The HUD trees: the reactor pane (ring, controls, systems, telemetry) and the one-row band fallback.
// Look (holo-console): the reactor raster dominates; thin rules, cyan light, gold titles. No fills outside
// the raster, so it reads on dark and light terminals alike.
import type { Hud, JarvisState } from '../types'
import { DIM, FRAME, GOLD, LIGHT, THEME, hex } from './ring'

const EDGE = FRAME // panel frames (amber or the old teal, per THEME)
const CYAN = LIGHT // the pane's light colour
const GOOD = '#3ddc84'
const WARN = '#ff3b4e'
const STEEL = DIM

export const LABEL: Record<JarvisState, string> = {
  idle: 'STANDING BY', listening: 'LISTENING', transcribing: 'TRANSCRIBING', thinking: 'THINKING',
  speaking: 'SPEAKING', error: 'ATTENTION',
}
const CAPTION: Record<JarvisState, string> = {
  idle: 'At your service.', listening: 'Go ahead, I’m listening.', transcribing: 'One moment…',
  thinking: 'Working on it…', speaking: 'Speaking.', error: '',
}

export type Actions = {
  talk: () => Promise<unknown>
  stop: () => Promise<unknown>
  mute: () => Promise<unknown>
  doctor: () => Promise<unknown>
  toggle: (id: string, enabled: boolean) => Promise<unknown>
  confirm: () => Promise<unknown>
}

// The surface's element table ($.ui.resolve(e)); Raster exists on the terminal only.
type Els = { Box: any; Text: any; Button: any; Raster?: any }
type Ring = { cols: number; rows: number; cells: string }

/** Ten cells for 0-15 s: green under 6 s, gold under 10 s, red beyond. */
export function gauge(seconds: number): { bar: string; color: string } {
  const filled = Math.max(1, Math.min(10, Math.round((seconds / 15) * 10)))
  return { bar: '▰'.repeat(filled) + '▱'.repeat(10 - filled), color: seconds < 6 ? GOOD : seconds < 10 ? GOLD : WARN }
}

const on = (hud: Hud, ids: string[]) => hud.features.some(f => ids.includes(f.id) && f.enabled)
const has = (hud: Hud, ids: string[]) => hud.features.some(f => ids.includes(f.id))

/**
 * The holo-console: the reactor raster across the pane with short labels on connector lines above and below
 * it (only values that are known), the caption, one row of controls, then SYSTEMS and TELEMETRY under thin
 * gold-titled rules. No fills outside the raster.
 */
export function hudTree(els: Els, hud: Hud, ring: Ring | null, act: Actions, agents: number | null = null) {
  const { Box, Text, Button, Raster } = els
  const color = hex(hud.state)
  const total = parseFloat(hud.latency)
  const [headline, detail] = hud.latency === '' ? ['—', ''] : [hud.latency.split(' (')[0], hud.latency.split(' (')[1]?.replace(')', '') ?? '']
  const dot = (lit: boolean) => <Text color={lit ? GOOD : STEEL}>{lit ? '●' : '○'}</Text>
  const tag = (k: string, label: string, lit: boolean) => (
    <Text key={k}><Text color={CYAN}>{label} </Text>{dot(lit)}</Text>
  )
  // labels from real data only: a feature the core never reported has no label
  const voice = hud.connected && has(hud, ['voice_out']) ? tag('voice', 'VOICE', on(hud, ['voice_out'])) : null
  const EARS = ['always_listen', 'wake_word', 'voice_in']
  const ears = hud.connected && has(hud, EARS) ? tag('ears', 'EARS', on(hud, EARS)) : null
  const tasks = agents === null ? null : <Text key="tasks" color={agents > 0 ? CYAN : STEEL}>{agents} {agents === 1 ? 'TASK' : 'TASKS'}</Text>
  const wire = (left: string, right: string, showL: boolean, showR: boolean) => (
    <Box flexDirection="row" justifyContent="space-between" paddingX={2}>
      <Text color={EDGE}>{showL ? left : ' '}</Text>
      <Text color={EDGE}>{showR ? right : ' '}</Text>
    </Box>
  )
  const labels = (l: unknown, r: unknown) => (
    <Box flexDirection="row" justifyContent="space-between">
      <Box>{l ?? <Text> </Text>}</Box>
      <Box>{r ?? <Text> </Text>}</Box>
    </Box>
  )
  // a thin rule sized to the pane body (about 42 columns), so the title never wraps
  const rule = (title: string, right = '') => (
    <Box flexDirection="row" columnGap={1} marginTop={1}>
      <Text bold color={GOLD}>◈ {title}</Text>
      <Text color={EDGE}>{'─'.repeat(Math.max(2, 36 - title.length - right.length))}</Text>
      {right !== '' && <Text dimColor>{right}</Text>}
    </Box>
  )
  const row = (label: string, value: unknown) => (
    <Box flexDirection="row" columnGap={1}>
      <Box width={6}><Text color={GOLD} dimColor>{label}</Text></Box>
      {value}
    </Box>
  )
  const top = voice !== null || ears !== null
  // thin frame accents round the raster: corner ticks and a short centre bar
  const frameRow = (l: string, mid: string, r: string) => (
    <Box flexDirection="row" justifyContent="space-between">
      <Text color={EDGE}>{l}</Text><Text color={EDGE} dimColor>{mid}</Text><Text color={EDGE}>{r}</Text>
    </Box>
  )
  return (
    <Box flexDirection="column" paddingX={1}>
      {top && labels(voice, ears)}
      {top && wire('╲┄┄─', '─┄┄╱', voice !== null, ears !== null)}
      {ring !== null && Raster !== undefined && THEME === 'amber' && frameRow('┌──╴', '╶─┄  ┄─╴', '╶──┐')}
      {ring !== null && Raster !== undefined && (
        <Box justifyContent="center">
          <Raster key="ring" columns={ring.cols} rows={ring.rows} cells={ring.cells} />
        </Box>
      )}
      {ring !== null && Raster !== undefined && THEME === 'amber' && frameRow('└──╴', '╶┄ ── ┄╴', '╶──┘')}
      {wire('╱┄┄─', '─┄┄╲', true, tasks !== null)}
      {labels(<Text bold color={color}>● {LABEL[hud.state]}</Text>, tasks)}
      <Box justifyContent="center">
        <Text italic color={color} wrap="wrap">{hud.state === 'error' ? hud.reason || 'Something needs attention.' : CAPTION[hud.state]}</Text>
      </Box>
      <Box flexDirection="row" flexWrap="nowrap" columnGap={1} justifyContent="center" marginTop={1}>
        <Button key="talk" label={hud.state === 'listening' ? '➤ Send' : '● Talk'} hotkey="t" variant="primary" onPress={act.talk} />
        <Button key="stop" label="■ Stop" hotkey="s" onPress={act.stop} />
        <Button key="mute" label={hud.muted ? '◍ Unmute' : '◌ Mute'} hotkey="m" onPress={act.mute} />
        <Button key="doctor" label="✚ Dr" hotkey="d" onPress={act.doctor} />
      </Box>
      {hud.guard != null && (
        <Box key="guard" flexDirection="column" borderStyle="round" borderColor={WARN} paddingX={1} marginTop={1}>
          <Text color={WARN} wrap="wrap">{hud.guard.sentence}</Text>
          <Box justifyContent="center">
            <Button key="confirm" label="⚠ Confirm" hotkey="y" variant="primary" onPress={act.confirm} />
          </Box>
        </Box>
      )}
      {rule('SYSTEMS', `${hud.features.filter(f => f.enabled).length}/${hud.features.length}`)}
      <Box flexDirection="row" flexWrap="wrap" columnGap={1}>
        {hud.features.map(f => (
          <Box key={`feature-row-${f.id}`} width={20}>
            <Button key={`feature-${f.id}`} plain dimColor={!f.enabled} label={`${f.enabled ? '◉' : '○'} ${f.label}`}
              onPress={() => act.toggle(f.id, !f.enabled)} />
          </Box>
        ))}
      </Box>
      {rule('TELEMETRY')}
      {row('HEARD', <Text wrap="truncate-end" color={CYAN}>{hud.heard === '' ? '—' : `“${hud.heard}”`}</Text>)}
      {row('SAID', <Text wrap="truncate-end">{hud.lastSpoken === '' ? '—' : `“${hud.lastSpoken}”`}</Text>)}
      {row('TURN', Number.isFinite(total)
        ? <Text color={gauge(total).color}>{gauge(total).bar} {headline}</Text>
        : <Text dimColor>—</Text>)}
      {detail !== '' && row('', <Text dimColor wrap="truncate-end">{detail}</Text>)}
      {row('CORE', <Text color={hud.connected ? GOOD : WARN}>{hud.connected ? '● online' : '○ offline'}{hud.muted ? ' · muted' : ''}</Text>)}
    </Box>
  )
}

/** What the mic is doing, from the real switches: recording, always listening, the wake word, or off. */
export function micState(hud: Hud): { text: string; color: string } {
  const on = (id: string) => hud.features.some(f => f.id === id && f.enabled)
  if (!hud.connected) return { text: 'mic: offline', color: STEEL }
  if (hud.state === 'listening') return { text: 'mic: recording', color: WARN }
  if (on('always_listen')) return { text: 'mic: always listening', color: CYAN }
  if (on('wake_word')) return { text: 'mic: “Hey Jarvis”', color: CYAN }
  return { text: 'mic: off', color: STEEL }
}

/**
 * The strip above the prompt, one row. Beside the pane it complements it (agents running, the mic, the last
 * voice turn); without the pane (`act` given and the pane hidden) it carries Talk and Stop and what was said.
 */
export function bandTree(els: Els, hud: Hud, act: Actions | null, agents = 0) {
  const { Box, Text, Button } = els
  const controls = act !== null && !hud.paneShown
  const mic = micState(hud)
  const turn = hud.latency === '' ? '' : hud.latency.split(' (')[0]
  const sep = (k: string) => <Text key={k} color={EDGE}> │ </Text>
  const tail = hud.state === 'error' ? hud.reason : controls ? hud.lastSpoken : ''
  return (
    <Box flexDirection="row" columnGap={1}>
      <Text bold color={GOLD}>◈ JARVIS</Text>
      <Text color={hex(hud.state)}>● {LABEL[hud.state].toLowerCase()}</Text>
      {controls && <Text key="sep-c" color={EDGE}>│</Text>}
      {controls && <Button key="talk" label={hud.state === 'listening' ? '➤ Send' : '● Talk'} onPress={act!.talk} />}
      {controls && <Button key="stop" label="■ Stop" onPress={act!.stop} />}
      {act !== null && hud.guard != null && <Button key="confirm" label="⚠ Confirm" onPress={act.confirm} />}
      <Box flexShrink={1}>
        <Text wrap="truncate-end">
          {agents > 0 && sep('s1')}
          {agents > 0 && <Text key="agents" color={CYAN}>⟳ {agents} {agents === 1 ? 'agent' : 'agents'} running</Text>}
          {sep('s2')}
          <Text key="mic" color={mic.color}>{mic.text}</Text>
          {turn !== '' && sep('s3')}
          {turn !== '' && <Text key="turn" dimColor>{turn} last voice turn</Text>}
          {tail !== '' && sep('s4')}
          {tail !== '' && <Text key="tail" dimColor color={hud.state === 'error' ? WARN : undefined}>{tail}</Text>}
        </Text>
      </Box>
    </Box>
  )
}
