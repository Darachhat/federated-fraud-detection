<script setup lang="ts">
const props = withDefaults(defineProps<{
  status : string
  size?  : 'sm' | 'md'
}>(), { size: 'md' })

const statusMap = computed<Record<string, { label: string; cls: string }>>(() => ({
  ACTIVE   : { label: 'Active', cls: 'bg-emerald-100 text-emerald-700 ring-emerald-200' },
  INACTIVE : { label: 'Inactive', cls: 'bg-slate-100 text-slate-500 ring-slate-200' },
  PENDING  : { label: 'Pending', cls: 'bg-amber-100 text-amber-700 ring-amber-200' },
  ERROR    : { label: 'Error', cls: 'bg-red-100 text-red-700 ring-red-200' },
  '1'      : { label: 'Active', cls: 'bg-emerald-100 text-emerald-700 ring-emerald-200' },
  '0'      : { label: 'Inactive', cls: 'bg-slate-100 text-slate-500 ring-slate-200' },
}))

const badge = computed(() => statusMap.value[props.status] ?? { label: props.status, cls: 'bg-slate-100 text-slate-500 ring-slate-200' })
const sizeClass = computed(() => props.size === 'sm' ? 'px-1.5 py-0.5 text-[10px]' : 'px-2.5 py-1 text-xs')
</script>

<template>
  <span
    :class="[
      'inline-flex items-center rounded-full font-normal ring-1',
      badge.cls,
      sizeClass
    ]"
  >
    {{ badge.label }}
  </span>
</template>
