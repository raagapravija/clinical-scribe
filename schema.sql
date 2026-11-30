-- Patient record schema for a shared Postgres database (for example Supabase).
-- Mirrors store.py (which uses SQLite locally). Moving to Postgres means pointing store.py at
-- this database; nothing else in the app changes. ALL DATA IS SYNTHETIC.

create table if not exists patients (
  id text primary key, name text not null, dob date, created_at timestamptz not null default now());

create table if not exists allergies (
  id bigint generated always as identity primary key,
  patient_id text not null references patients(id),
  substance text not null, reaction text, encounter_id text, approved_by text not null,
  recorded_at timestamptz not null default now());

create table if not exists medications (
  id bigint generated always as identity primary key,
  patient_id text not null references patients(id),
  name text not null, dose text, frequency text,
  status text not null check (status in ('active','stopped')),
  started_encounter text, stopped_encounter text, approved_by text not null,
  updated_at timestamptz not null default now());

create table if not exists conditions (
  id bigint generated always as identity primary key,
  patient_id text not null references patients(id),
  name text not null, certainty text not null default 'confirmed',
  status text not null default 'active' check (status in ('active','resolved')),
  encounter_id text, approved_by text not null, updated_at timestamptz not null default now());

create table if not exists encounters (
  id text primary key, patient_id text not null references patients(id),
  status text not null, signed_by text, decided_at timestamptz not null default now(),
  note jsonb not null);

-- Every approved change, never edited or deleted.
create table if not exists record_changes (
  id bigint generated always as identity primary key,
  patient_id text not null references patients(id),
  encounter_id text, change jsonb not null, approved_by text not null,
  applied_at timestamptz not null default now());

-- With Supabase, turn on row-level security and allow only INSERT and SELECT on
-- record_changes (no UPDATE or DELETE), so the change history cannot be rewritten:
--   alter table record_changes enable row level security;
--   create policy "insert changes" on record_changes for insert to authenticated with check (true);
--   create policy "read changes"   on record_changes for select to authenticated using (true);
