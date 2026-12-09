export type JarvisState = 'idle' | 'listening' | 'transcribing' | 'thinking' | 'speaking' | 'error'

export type FeatureFlag = { id: string; label: string; enabled: boolean }

export type Hud = {
  state: JarvisState
  reason: string
  connected: boolean
  muted: boolean
  features: FeatureFlag[]
  heard: string
  lastSpoken: string
  latency: string
  paneShown: boolean
  guard?: { hash: string; sentence: string } | null // F13: a guard question awaiting "confirm"
}

declare module 'claude-code' {
  interface PluginState {
    jarvis: { hud: Shaped<Hud>; agents: string[] }
  }
}
