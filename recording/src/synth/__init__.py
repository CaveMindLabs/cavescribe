"""The synthetic recordings: chat-like screen recordings whose truth is known.

A scenario (a JSON file in testdata/scenarios/) describes one or more scenes
(an app's page, its bars, a scroll trajectory, floating overlays) and the
transitions between them. `synth.record.record()` renders every frame,
encodes an H.264 MP4 like a phone's recorder, and returns the truth: each
frame's time, scene and content position. The cutter never imports this
package: the truth is only for the tests.
"""
