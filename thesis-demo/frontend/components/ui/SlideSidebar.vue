<script setup lang="ts">
defineProps<{
  show: boolean
  title?: string
  subtitle?: string
  width?: string   // e.g. 'max-w-2xl' (default: max-w-xl)
  zIndexPanel?: string // e.g. 'z-[60]'
  zIndexBackdrop?: string // e.g. 'z-[55]'
}>()

defineEmits<{ (e: 'close'): void }>()
</script>

<template>
  <Teleport to="body">
    <Transition name="sidebar-backdrop">
      <div
        v-if="show"
        :class="['fixed inset-0 bg-black/30 backdrop-blur-[2px]', zIndexBackdrop || 'z-40']"
        @click="$emit('close')"
      />
    </Transition>

    <Transition name="sidebar-panel">
      <div
        v-if="show"
        :class="['fixed inset-y-0 right-0 flex flex-col bg-white shadow-2xl ring-1 ring-slate-200 w-full', width || 'max-w-2xl', zIndexPanel || 'z-50']"
      >
        <!-- Header -->
        <div class="flex shrink-0 items-center justify-between border-b border-slate-100 bg-slate-50 px-5 py-4">
          <div class="min-w-0">
            <p v-if="title" class="truncate font-normal text-slate-800">{{ title }}</p>
            <p v-if="subtitle" class="mt-0.5 truncate text-xs text-slate-400">{{ subtitle }}</p>
          </div>
          <button
            class="ml-4 flex h-8 w-8 shrink-0 items-center justify-center rounded-lg text-slate-400 hover:bg-slate-200 hover:text-slate-700 transition"
            @click="$emit('close')"
          >
            <span class="material-icons-outlined text-[18px]">close</span>
          </button>
        </div>

        <!-- Scrollable body -->
        <div class="flex-1 overflow-y-auto">
          <slot />
        </div>

        <!-- Optional footer slot -->
        <div v-if="$slots.footer" class="shrink-0 border-t border-slate-100 bg-white px-5 py-4">
          <slot name="footer" />
        </div>
      </div>
    </Transition>
  </Teleport>
</template>

<style scoped>
/* Backdrop */
.sidebar-backdrop-enter-active, .sidebar-backdrop-leave-active { transition: opacity 0.25s ease; }
.sidebar-backdrop-enter-from, .sidebar-backdrop-leave-to       { opacity: 0; }

/* Panel slide */
.sidebar-panel-enter-active, .sidebar-panel-leave-active { transition: transform 0.28s cubic-bezier(0.4,0,0.2,1); }
.sidebar-panel-enter-from, .sidebar-panel-leave-to       { transform: translateX(100%); }
</style>
