// Full-terminal Jarvis mode: the boot panel, a label on each reply, a header on each tool call, a gold mark
// on notices and session modes, and the agent count the strip above the prompt reads. Each hook wraps the engine's own row
// (`await next(e)`), so text, links, copying, folding, output and permissions stay the engine's. Terminal only,
// cheap, no timers; every hook passes straight through when no Jarvis session runs, and falls back to the
// engine's row if it throws.
import { atom, read, update } from 'claude-code'
import type { EngineInterface, Register } from 'claude-code'

import type { Hud } from '../types'
import { CYAN, GOLD, ringCells } from './ring'

type On = Parameters<Register>[0]
type $ = EngineInterface

// The same HUD value register.tsx owns and writes, read here while drawing so the boot panel redraws as the
// feature switches arrive. Only register.tsx writes it; if its shape tag moves on, this reads the fallback
// ("awaiting core") rather than a value it does not know.
const HUD_FALLBACK: Hud = {
  state: 'idle', reason: '', connected: false, muted: false, features: [], heard: '', lastSpoken: '', latency: '', paneShown: false,
}
const hudView = atom({ plugin: 'jarvis', key: 'hud' } as const, HUD_FALLBACK, { shape: 'hud-1' })

const EDGE = '#1d6f8a'
const STEEL = '#3f8cc8'
const RED = '#ff3b4e'
const GOOD = '#3ddc84'

// Background agents the main agent sent out and that have not reported yet: the strip's "running" count.
// In $.state so a reload keeps the count and the strip redraws when it changes.
const agents = atom({ plugin: 'jarvis', key: 'agents' } as const, [] as string[])

/** The HUD, read while drawing so the drawing follows it. */
export async function readHudView($: $): Promise<Hud> {
  return read($, hudView)
}

/** How many of the main agent's background agents are still running; read while drawing, so it redraws. */
export async function agentsRunning($: $): Promise<number> {
  return (await read($, agents)).length
}

/** `mcp__server__tool` reads as `server · tool`; built-in names stay as they are. */
export function toolLabel(tool: string): string {
  if (!tool.startsWith('mcp__')) return tool
  const parts = tool.slice(5).split('__').filter(p => p !== '')
  return parts.slice(-2).join(' · ').replace(/^claude_ai_/, '')
}

type Op = { glyph: string; word: string; color: string }
export function opState(p: { isRunning: boolean; isErrored: boolean; isInterrupted: boolean }): Op {
  if (p.isInterrupted) return { glyph: '■', word: 'interrupted', color: GOLD }
  if (p.isErrored) return { glyph: '✕', word: 'failed', color: RED }
  if (p.isRunning) return { glyph: '⟳', word: 'running…', color: CYAN }
  return { glyph: '✓', word: 'complete', color: STEEL }
}

// The boot checklist, from the real feature switches jarvisd reports. Before it has reported: "awaiting core".
type Check = { name: string; on: boolean | null; detail: string }
export function bootChecks(h: Hud): Check[] {
  const f = (id: string) => h.features.find(x => x.id === id)
  const known = h.features.length > 0
  const any = (...ids: string[]) => ids.map(f).filter(x => x !== undefined && x.enabled).map(x => x!.label)
  const item = (name: string, ids: string[], off: string): Check => {
    if (!known) return { name, on: null, detail: 'awaiting core' }
    const on = any(...ids)
    return { name, on: on.length > 0, detail: on.length > 0 ? on.join(' + ') : off }
  }
  const down = h.state === 'error' && h.reason === 'jarvisd down'
  return [
    { name: 'Core', on: h.connected ? true : down ? false : null, detail: h.connected ? 'jarvisd linked' : down ? 'jarvisd down' : 'linking…' },
    item('Voice', ['voice_out'], 'off'),
    item('Ears', ['always_listen', 'wake_word', 'voice_in'], 'off'),
    item('Eyes', ['screen_eyes', 'camera_eyes'], 'off'),
    item('Narration', ['narration'], 'off'),
  ]
}

/**
 * Whether a row's top (the blank row a label is painted over) is in the viewport. With it scrolled away the
 * label would land on the row's first visible line and cover text, so it is left off; the hook re-runs as the
 * row crosses the viewport's edge.
 */
function topInView(onScreen: { first: number } | null | undefined): boolean {
  return onScreen == null || onScreen.first === 0
}

/** The fail-safe for every drawing hook here: on a throw, the engine's own row. */
function pass($: $, e: any, next: any) {
  return next(e)
}

export function registerChrome(on: On, active: () => boolean): void {
  // Boot panel: a static reactor beside the name and a checklist of what is really on.
  on('ui.render', { component: 'Welcome' }, async ($, e, next) => {
    if (!active() || e.surface !== 'terminal') return next(e)
    const { Box, Text, Raster } = $.ui.resolve(e)
    const p = e.props
    const st = await read($, hudView)
    const cols = e.viewport?.columns ?? 80
    const ring = cols >= 64 ? { cols: 18, rows: 9 } : null
    const checks = bootChecks(st)
    const online = checks.every(c => c.on === true)
    return (
      <Box flexDirection="row" borderStyle="round" borderColor={EDGE} paddingX={2} columnGap={3}>
        {ring !== null && Raster !== undefined && (
          <Box flexDirection="column" justifyContent="center">
            <Raster key="boot-ring" columns={ring.cols} rows={ring.rows}
              cells={ringCells(st.connected ? 'thinking' : 'idle', 0, [], ring.cols, ring.rows)} />
          </Box>
        )}
        <Box flexDirection="column" flexGrow={1}>
          <Box flexDirection="row" justifyContent="space-between" columnGap={4}>
            <Text bold color={GOLD}>◈  J A R V I S</Text>
            <Text color={st.connected ? CYAN : RED}>{st.connected ? '● online' : '○ offline'}</Text>
          </Box>
          <Text italic color={CYAN}>At your service, sir. Press Talk, or just type.</Text>
          <Box marginTop={1} flexDirection="column">
            <Text color={GOLD}>{online ? 'SYSTEMS ONLINE' : 'SYSTEMS'}</Text>
            {checks.map(c => (
              <Box key={`boot-${c.name}`} flexDirection="row" columnGap={1}>
                <Text color={c.on === true ? GOOD : c.on === false ? RED : STEEL}>{c.on === true ? '◉' : c.on === false ? '✕' : '○'}</Text>
                <Box width={10}><Text>{c.name}</Text></Box>
                <Text dimColor wrap="truncate-end">{c.detail}</Text>
              </Box>
            ))}
          </Box>
          <Box marginTop={1} flexDirection="column">
            <Text dimColor wrap="truncate-end">{[p.model, p.plan, `v${p.version}`].filter(Boolean).join('  ·  ')}</Text>
            {p.cwd !== '' && <Text dimColor wrap="truncate-start">{p.cwd}</Text>}
          </Box>
        </Box>
      </Box>
    )
  }).catch(pass)

  // Replies: a gold label row over the first block; the block itself is the engine's (markdown, links, copy).
  on('ui.render', { component: 'AssistantMessage' }, async ($, e, next) => {
    if (!active() || e.surface !== 'terminal' || !e.props.isFirstOfReply || e.props.isSummary === true) return next(e)
    const { Box, Text } = $.ui.resolve(e)
    // Painted over the blank row the engine leaves above a reply, so the label sits on the reply's bullet line
    // and adds no row; the engine's own row is drawn whole beneath it.
    const row = await next(e)
    if (!topInView(e.props.onScreen)) return row
    return (
      <Box flexDirection="column">
        {row}
        <Box position="absolute" top={0} left={0} right={0}><Text bold color={GOLD}>◈ JARVIS</Text></Box>
      </Box>
    )
  }).catch(pass)

  // Tool calls as operations: a one-line header coloured by state over the engine's own row and output.
  on('ui.render', { component: 'ToolUse' }, async ($, e, next) => {
    if (!active() || e.surface !== 'terminal') return next(e)
    const { Box, Text } = $.ui.resolve(e)
    const s = opState(e.props)
    const row = await next(e)
    const header = (
      <Text wrap="truncate-end">
        <Text color={s.color}>◈ </Text>
        <Text color={GOLD}>OPERATION</Text>
        <Text color={EDGE}> · </Text>
        <Text bold color={s.color}>{toolLabel(e.props.tool)}</Text>
        <Text color={EDGE}> · </Text>
        <Text color={s.color}>{s.glyph} {s.word}</Text>
      </Text>
    )
    // In the transcript the engine leaves a blank row above each tool row: the header is painted there, adding
    // no row. Expanded views (ctrl+o, an unfolded group) may pack rows tight, so there it is its own row.
    if (!topInView(e.props.onScreen)) return row
    if (e.props.isExpanded === true) {
      return (
        <Box flexDirection="column">
          {header}
          {row}
        </Box>
      )
    }
    return (
      <Box flexDirection="column">
        {row}
        <Box position="absolute" top={0} left={0} right={0}>{header}</Box>
      </Box>
    )
  }).catch(pass)

  // Notices under the logo and the footer's mode labels: a gold mark beside the engine's own text.
  on('ui.render', { component: 'InfoNotice' }, async ($, e, next) => {
    if (!active() || e.surface !== 'terminal') return next(e)
    const { Box, Text } = $.ui.resolve(e)
    return (
      <Box flexDirection="row">
        <Text color={GOLD}>◈ </Text>
        {await next(e)}
      </Box>
    )
  }).catch(pass)

  on('ui.render', { component: 'SessionMode' }, async ($, e, next) => {
    if (!active() || e.surface !== 'terminal' || e.props.modes.length === 0) return next(e)
    const { Box, Text } = $.ui.resolve(e)
    return (
      <Box flexDirection="row">
        <Text color={GOLD}>◈ </Text>
        {await next(e)}
      </Box>
    )
  }).catch(pass)

  // Agent tracking for the strip: the main agent's background agents, the same ones narration reports. The
  // matchers keep these apart from register.tsx's own agent hooks (one matcher-less hook per event).
  on('agent.spawn', { background: true }, async ($, e, next) => {
    const r = await next(e)
    if (active() && e.parentAgentId === undefined && e.background && e.workflow === undefined && r.deny === undefined && r.agentId !== undefined) {
      const id = r.agentId
      void update($, agents, ids => (ids.includes(id) ? ids : [...ids, id].slice(-50))).catch(() => undefined)
    }
    return r
  })
  on('agent.report', { agentId: /./ }, async ($, e, next) => {
    const r = await next(e)
    if (active() && (await read($, agents).catch(() => [] as string[])).includes(e.agentId)) {
      void update($, agents, ids => ids.filter(x => x !== e.agentId)).catch(() => undefined)
    }
    return r
  })
}
