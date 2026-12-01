-- SHSMS / Supabase PostgreSQL. Run as database owner in the SQL editor.
begin;
create extension if not exists pgcrypto;

create table if not exists public.cameras (
  id uuid primary key default gen_random_uuid(), name text not null,
  location text not null default '', configuration jsonb not null default '{}',
  created_at timestamptz not null default now()
);
create table if not exists public.monitoring_sessions (
  id uuid primary key default gen_random_uuid(), camera_id uuid not null references public.cameras(id),
  mode text not null check (mode in ('LIVE','SIMULATION','BENCHMARK')),
  started_at timestamptz not null default now(), ended_at timestamptz, configuration jsonb not null default '{}'
);
create table if not exists public.model_versions (
  id uuid primary key default gen_random_uuid(), name text not null, sha256 text unique,
  class_mapping jsonb not null, metadata jsonb not null default '{}', created_at timestamptz not null default now()
);
create table if not exists public.violations (
  id uuid primary key, camera_id uuid not null references public.cameras(id),
  session_id uuid not null references public.monitoring_sessions(id), track_id bigint not null,
  violation_type text not null check (violation_type in ('NONE','WRONG')),
  mode text not null check (mode in ('LIVE','SIMULATION','BENCHMARK')),
  created_at timestamptz not null default now(), ended_at timestamptz,
  duration double precision not null default 0 check (duration >= 0),
  acknowledged boolean not null default false, false_alarm boolean not null default false,
  metadata jsonb not null default '{}'
);
create table if not exists public.violation_evidence (
  id uuid primary key default gen_random_uuid(), violation_id uuid not null references public.violations(id) on delete cascade,
  kind text not null, storage_path text not null, metadata jsonb not null default '{}',
  created_at timestamptz not null default now(), unique(violation_id,kind)
);
create table if not exists public.performance_metrics (
  id uuid primary key default gen_random_uuid(), session_id uuid references public.monitoring_sessions(id),
  sampled_at timestamptz not null default now(), metrics jsonb not null
);
create table if not exists public.notification_logs (
  id uuid primary key default gen_random_uuid(), violation_id uuid references public.violations(id) on delete cascade,
  destination text not null, state text not null, attempt integer not null default 0,
  latency_ms double precision, error text, created_at timestamptz not null default now()
);
create table if not exists public.connection_logs (
  id uuid primary key default gen_random_uuid(), camera_id uuid references public.cameras(id),
  service text, state text not null, latency_ms double precision, created_at timestamptz not null default now()
);
create table if not exists public.system_logs (
  id uuid primary key default gen_random_uuid(), level text not null, message text not null,
  metadata jsonb not null default '{}', created_at timestamptz not null default now()
);
create table if not exists public.devices (
  id uuid primary key default gen_random_uuid(), name text not null, mqtt_device_id text unique not null,
  last_seen timestamptz, state text not null default 'UNKNOWN', configuration jsonb not null default '{}'
);
create table if not exists public.settings (
  id uuid primary key default gen_random_uuid(), scope text unique not null, configuration jsonb not null,
  updated_at timestamptz not null default now()
);
create table if not exists public.benchmark_runs (
  id uuid primary key default gen_random_uuid(), model_version_id uuid references public.model_versions(id),
  configuration jsonb not null, results jsonb not null, created_at timestamptz not null default now()
);

create index if not exists violations_camera_time on public.violations(camera_id,created_at desc);
create index if not exists violations_mode_type_time on public.violations(mode,violation_type,created_at desc);
create index if not exists monitoring_sessions_camera_time on public.monitoring_sessions(camera_id,started_at desc);
create index if not exists metrics_session_time on public.performance_metrics(session_id,sampled_at desc);
create index if not exists notifications_event_time on public.notification_logs(violation_id,created_at desc);
create index if not exists connections_camera_time on public.connection_logs(camera_id,created_at desc);
create index if not exists logs_level_time on public.system_logs(level,created_at desc);

-- Local backend uses a service-role key. No anonymous or generic authenticated access.
-- Add organization-specific JWT policies before exposing any direct client database access.
do $$ declare tbl text; begin
  foreach tbl in array array['cameras','monitoring_sessions','violations','violation_evidence','performance_metrics',
     'notification_logs','connection_logs','system_logs','devices','model_versions','settings','benchmark_runs'] loop
    execute format('alter table public.%I enable row level security',tbl);
    execute format('revoke all on public.%I from anon, authenticated',tbl);
    execute format('grant all on public.%I to service_role',tbl);
  end loop;
end $$;

insert into storage.buckets(id,name,public,file_size_limit,allowed_mime_types)
values ('helmet-evidence','helmet-evidence',false,20971520,array['image/jpeg'])
on conflict(id) do update set public=false,file_size_limit=excluded.file_size_limit,allowed_mime_types=excluded.allowed_mime_types;

-- Private objects are accessed through backend service-role signed URLs (300 second expiry).
-- Storage retention must delete objects via the Storage API before deleting metadata.
commit;
