<script setup lang="ts">
type DetailField = {
  label: string
  value: string
}

type DetailSection = {
  title: string
  icon: string
  fields: DetailField[]
}

type TempleteDetail = {
  code: string
  name: string
  status: '1' | '0' | 'ACTIVE' | 'INACTIVE'
  description: string
  sections: DetailSection[]
}

const props = withDefaults(
  defineProps<{
    show: boolean
    loading?: boolean
    notFound?: boolean
    detail?: TempleteDetail | null
  }>(),
  {
    loading: false,
    notFound: false,
    detail: null,
  },
)

const emit = defineEmits<{
  (e: 'close'): void
  (e: 'edit', detail: TempleteDetail): void
  (e: 'refresh'): void
}>()

const fallbackDetail: TempleteDetail = {
  code: 'TMP-001',
  name: 'Template Detail',
  status: '1',
  description: 'Use this component as the base pattern for detail sidebars.',
  sections: [
    {
      title: 'General Info',
      icon: 'info',
      fields: [
        { label: 'Code', value: 'TMP-001' },
        { label: 'Name', value: 'Template Detail' },
        { label: 'Owner', value: 'Frontend Team' },
      ],
    },
    {
      title: 'Configuration',
      icon: 'settings',
      fields: [
        { label: 'Mode', value: 'Default' },
        { label: 'Version', value: '1.0.0' },
        { label: 'Updated At', value: '2026-05-14' },
      ],
    },
  ],
}

const currentDetail = computed(() => props.detail || fallbackDetail)
</script>

<template>
  <UiSlideSidebar
    :show="show"
    width="max-w-full sm:max-w-2xl"
    :title="currentDetail.name"
    :subtitle="currentDetail.code"
    @close="emit('close')"
  >
    <div class="space-y-4 p-3 sm:p-6">
      <div v-if="loading" class="space-y-4 animate-pulse">
        <div class="rounded-lg bg-white p-6 shadow-sm ring-1 ring-slate-200">
          <div class="mb-5 flex items-center gap-4">
            <div class="h-14 w-14 rounded-lg bg-slate-100" />
            <div class="flex-1 space-y-3">
              <div class="h-4 w-2/3 rounded bg-slate-100" />
              <div class="h-3 w-1/3 rounded bg-slate-100" />
            </div>
          </div>
          <div v-for="i in 5" :key="i" class="mt-3 h-4 rounded bg-slate-100" />
        </div>
      </div>

      <div
        v-else-if="notFound"
        class="rounded-lg bg-white py-16 text-center shadow-sm ring-1 ring-slate-200"
      >
        <span class="material-icons-outlined text-[48px] text-slate-300">search_off</span>
        <p class="mt-3 text-slate-400">No detail found</p>
      </div>

      <template v-else>
        <div class="rounded-lg bg-white p-6 shadow-sm ring-1 ring-slate-200">
          <div class="flex flex-col gap-4 sm:flex-row sm:items-start sm:justify-between">
            <div class="flex items-center gap-4">
              <div class="flex h-14 w-14 items-center justify-center rounded-lg bg-slate-100 text-lg font-semibold text-slate-600">
                {{ currentDetail.code.slice(0, 2) }}
              </div>
              <div>
                <p class="font-mono text-xs uppercase tracking-wider text-slate-400">
                  Detail Code
                </p>
                <p class="mt-0.5 font-mono text-xl font-medium text-slate-800">
                  {{ currentDetail.code }}
                </p>
                <UiStatusBadge :status="currentDetail.status" />
              </div>
            </div>

            <button
              class="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-4 py-2 text-sm font-medium text-slate-700 transition hover:bg-slate-50"
              @click="emit('edit', currentDetail)"
            >
              <span class="material-icons-outlined text-[16px]">edit</span>
              Edit
            </button>
          </div>

          <p class="mt-5 text-sm leading-6 text-slate-600">
            {{ currentDetail.description }}
          </p>
        </div>

        <div class="grid gap-4 lg:grid-cols-2">
          <section
            v-for="section in currentDetail.sections"
            :key="section.title"
            class="rounded-lg bg-white p-6 shadow-sm ring-1 ring-slate-200"
          >
            <h2 class="flex items-center gap-2 text-base font-medium text-slate-700">
              <span class="material-icons-outlined text-[18px] text-slate-400">
                {{ section.icon }}
              </span>
              {{ section.title }}
            </h2>

            <dl class="mt-5 space-y-4">
              <div
                v-for="field in section.fields"
                :key="field.label"
                class="flex flex-col gap-0.5"
              >
                <dt class="text-[11px] uppercase tracking-wider text-slate-400">
                  {{ field.label }}
                </dt>
                <dd class="text-sm font-medium text-slate-700">
                  {{ field.value || '-' }}
                </dd>
              </div>
            </dl>
          </section>
        </div>
      </template>
    </div>

    <template #footer>
      <div class="flex justify-end gap-3">
        <button
          class="rounded-lg border border-slate-200 px-4 py-2 text-sm font-medium text-slate-600 transition hover:bg-slate-50"
          @click="emit('close')"
        >
          Close
        </button>
        <button
          class="inline-flex items-center gap-1.5 rounded-lg bg-slate-700 px-4 py-2 text-sm font-medium text-white transition hover:bg-slate-800"
          @click="emit('refresh')"
        >
          <span class="material-icons-outlined text-[16px]">refresh</span>
          Refresh
        </button>
      </div>
    </template>
  </UiSlideSidebar>
</template>
