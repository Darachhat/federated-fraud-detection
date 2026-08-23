<script setup lang="ts">
interface Props {
  code: 'en' | 'km' | 'ko'
  size?: 'sm' | 'md' | 'lg'
}

const props = withDefaults(defineProps<Props>(), {
  size: 'sm'
})

const sizeClasses = computed(() => {
  switch (props.size) {
    case 'lg': return 'w-7 h-5'
    case 'md': return 'w-6 h-4'
    case 'sm':
    default:   return 'w-[18px] h-[13.5px]'
  }
})

const flagSrc = computed(() => {
  switch (props.code) {
    case 'km': return '/flags/kh.svg'
    case 'ko': return '/flags/kr.svg'
    case 'en':
    default:   return '/flags/gb.svg'
  }
})

const flagAlt = computed(() => {
  switch (props.code) {
    case 'km': return 'Official Flag of Cambodia'
    case 'ko': return 'Official Flag of South Korea'
    case 'en':
    default:   return 'Official Flag of United Kingdom'
  }
})
</script>

<template>
  <span
    class="inline-flex items-center justify-center shrink-0 overflow-hidden border border-white/20 shadow-xs select-none bg-ink"
    :class="sizeClasses"
    style="border-radius: 1.5px"
    aria-hidden="true"
  >
    <img
      :src="flagSrc"
      :alt="flagAlt"
      class="w-full h-full object-cover block"
      loading="eager"
    />
  </span>
</template>
