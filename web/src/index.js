// Official @nmr-live/player ES module entry point.
// Exposes the headless NmrPlayer controller, <nmr-video> Web Component,
// WebTransport/MoQ live transport, NMR2.5 WASM unpacker helpers, and client-core primitives.

import {registerNmrVideo} from './nmr_video_element.js';

export {NmrPlayer} from './nmr_player.js';
export {
  NMR_VIDEO_OBSERVED_ATTRIBUTES,
  NmrVideoElement,
  createNmrVideoElementClass,
  registerNmrVideo,
} from './nmr_video_element.js';
export {
  MOQ_CTRL,
  MOQ_DGRAM,
  MOQ_TRACK,
  MOQ_VERSION,
  MoqChunkReassembler,
  MoqLiveTransport,
  packMoqObject,
  packSteerDatagram,
  unpackMoqObject,
  unpackSteerDatagram,
} from './transport_moq.js';
export {
  applyLatentGrade,
  auditNmrl,
  createLiveDecoder,
  decodeChunks,
  mcSlerpInterpolate,
  morphLatentStreams,
  parseLiveInit,
  parseNmrl,
  slerpInterpolate2x,
} from './nmr2_unpacker.js';
export {PlaybackFSM} from './playback_fsm.js';
export {LatentStore} from './latent_store.js';
export {BackendSupervisor} from './backends/supervisor.js';
export {PROFILES, detectDefaultProfileName, resolveProfile} from './profiles.js';
export {display} from './display.js';

// Auto-register <nmr-video> when imported in a browser environment.
registerNmrVideo();
