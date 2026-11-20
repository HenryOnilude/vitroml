<!--
  Hero: one promise, one sentence, then the live picture (slot) that shows it.
  Everything else a newcomer needs is labelled on the picture itself.
-->
<section class="bg-white border border-hairline rounded shadow-subtle px-4 sm:px-6 py-5">
  <div class="max-w-3xl">
    <h1 class="text-[1.65rem] leading-[1.15] sm:text-[2.2rem] sm:leading-[1.12] font-black tracking-tight text-ink font-serif">
      Switch off one part of a tiny AI and see if its next word changes
    </h1>
    <p class="text-sm text-ink-secondary leading-relaxed mt-2 font-sans">
      Vitro runs a small story-writing AI in your browser so you can see which earlier words
      one of its parts looks back at, and what the AI writes when that part is switched off.
    </p>
    <p class="mt-1.5 text-[11px] font-mono text-ink-muted">
      stories15M · 15M parameters · runs on your device, nothing is sent to a server
    </p>
  </div>

  <div class="mt-4 pt-4 border-t border-hairline">
    <slot />
  </div>
</section>
