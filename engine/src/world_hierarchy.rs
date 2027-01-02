//! Prefabs, and parents and children (pivots, bones, attached lamps).
//!
//! Part of `impl World`, split from `world.rs` by topic.

use super::*;

impl World {
    // ---- Prefabs (see `crate::prefab`) ----

    /// Place a prefab: makes its parts (hung on a new root pivot at `place`)
    /// and lamps. Move or despawn the root to move or remove all of it.
    pub fn spawn_prefab(
        &mut self,
        prefab: &crate::prefab::Prefab,
        place: Place,
    ) -> EngineResult<crate::prefab::Spawned> {
        use crate::prefab::PartKind;
        prefab.validate()?;
        let root = self.spawn_pivot(place);
        let mut ids: Vec<EntityId> = Vec::with_capacity(prefab.parts.len());
        let mut bodies = Vec::new();
        let result = (|| -> EngineResult<()> {
            for part in &prefab.parts {
                let id = match &part.kind {
                    PartKind::Pivot => self.spawn_pivot(Place::default()),
                    PartKind::Mesh(mesh) => {
                        let id = self.place((**mesh).clone(), Place::default())?;
                        if !part.casts_shadow {
                            self.set_casts_shadow(id, false)?;
                        }
                        id
                    }
                    PartKind::Model { model, clip } => {
                        let id = self.spawn_animated_shared(model.clone(), Place::default())?;
                        if let Some(clip) = clip {
                            self.play_animation(id, clip)?;
                        }
                        id
                    }
                };
                ids.push(id);
                let parent = part.parent.map(|i| ids[i]).unwrap_or(root);
                self.attach(id, parent, part.place)?;
                if let Some(body) = &part.body {
                    bodies.push((id, body.clone()));
                }
            }
            Ok(())
        })();
        let mut lamps = Vec::new();
        let result = result.and_then(|()| {
            for l in &prefab.lamps {
                let on = l.on.map(|i| ids[i]).unwrap_or(root);
                let lamp = self.add_lamp(l.lamp)?;
                lamps.push(lamp);
                match &l.bone {
                    Some(bone) => self.attach_lamp_to_bone(lamp, on, bone, l.lamp.position)?,
                    None => self.attach_lamp(lamp, on, l.lamp.position)?,
                }
            }
            // Bodies last, once every part sits where it belongs.
            for (id, body) in bodies {
                self.add_body(id, body)?;
            }
            Ok(())
        });
        self.prefab_instances.insert(
            root,
            PrefabInstance {
                prefab: prefab.name().to_string(),
                parts: ids.clone(),
                lamps: lamps.clone(),
            },
        );
        if let Err(e) = result {
            self.despawn(root);
            return Err(e);
        }
        Ok(crate::prefab::Spawned {
            root,
            parts: prefab
                .parts
                .iter()
                .zip(&ids)
                .map(|(p, id)| (p.name.clone(), *id))
                .collect(),
            lamps,
        })
    }

    /// Remember a prefab under its name, for [`Self::spawn_named`] and for
    /// loading saved worlds. Registering the same name again replaces it.
    pub fn register_prefab(&mut self, prefab: crate::prefab::Prefab) -> EngineResult<()> {
        prefab.validate()?;
        self.prefabs
            .insert(prefab.name().to_string(), Arc::new(prefab));
        Ok(())
    }

    pub fn prefab(&self, name: &str) -> Option<&crate::prefab::Prefab> {
        self.prefabs.get(name).map(|p| &**p)
    }

    /// Place a registered prefab by name.
    pub fn spawn_named(
        &mut self,
        name: &str,
        place: Place,
    ) -> EngineResult<crate::prefab::Spawned> {
        let prefab = self
            .prefabs
            .get(name)
            .cloned()
            .ok_or_else(|| EngineError::InvalidValue(format!("no prefab called {name:?}")))?;
        self.spawn_prefab(&prefab, place)
    }

    /// Which prefab a root entity was made from.
    pub fn prefab_of(&self, root: EntityId) -> Option<&str> {
        self.prefab_instances.get(&root).map(|p| p.prefab.as_str())
    }

    // ---- Parents and children (see `crate::hierarchy`) ----

    /// An invisible handle with a place: group things under it with
    /// [`Self::attach`] and move them all at once.
    pub fn spawn_pivot(&mut self, place: Place) -> EntityId {
        let id = EntityId(self.next_id);
        self.next_id += 1;
        self.hierarchy.pivots.insert(id, place.to_matrix());
        id
    }

    /// Hang `child` on `parent` at `local` (relative to the parent). From now
    /// on the child follows the parent, and [`Self::set_place`] on the child
    /// is relative to it.
    pub fn attach(&mut self, child: EntityId, parent: EntityId, local: Place) -> EngineResult<()> {
        self.link_child(child, parent, local.to_matrix(), None)
    }

    /// Hang `child` on a bone of an animated `parent` (`"hand_r"`, `"head"`),
    /// at `local` relative to the bone. It moves with the animation.
    pub fn attach_to_bone(
        &mut self,
        child: EntityId,
        parent: EntityId,
        bone: &str,
        local: Place,
    ) -> EngineResult<()> {
        let bone = self.bone_index(parent, bone)?;
        self.link_child(child, parent, local.to_matrix(), Some(bone))
    }

    /// Give `child` a new parent (or none) without moving it on screen.
    pub fn set_parent(&mut self, child: EntityId, parent: Option<EntityId>) -> EngineResult<()> {
        let world = self.world_transform(child)?;
        match parent {
            None => {
                if self.hierarchy.unlink(child).is_some() {
                    self.write_matrix(child, world)?;
                    // Let go of a character: it may be ground again.
                    self.ground_status_may_change(child);
                }
                Ok(())
            }
            Some(parent) => {
                let frame = self.world_transform(parent)?;
                self.link_child(child, parent, frame.inverse() * world, None)
            }
        }
    }

    /// Let go of the parent; the entity stays where it is.
    pub fn detach(&mut self, child: EntityId) -> EngineResult<()> {
        self.set_parent(child, None)
    }

    pub fn parent(&self, id: EntityId) -> Option<EntityId> {
        self.hierarchy.links.get(&id).map(|l| l.parent)
    }

    pub fn children(&self, id: EntityId) -> &[EntityId] {
        self.hierarchy.children_of(id)
    }

    /// Where an entity (mesh, animated model or pivot) really is, parents
    /// included.
    pub fn world_transform(&self, id: EntityId) -> EngineResult<Mat4> {
        self.matrix_of(id).ok_or(EngineError::UnknownEntity)
    }

    /// Where a bone of an animated entity is in the world this frame.
    pub fn bone_transform(&self, id: EntityId, bone: &str) -> EngineResult<Mat4> {
        let index = self.bone_index(id, bone)?;
        let e = self.animated.get(&id).ok_or(EngineError::UnknownEntity)?;
        if let Some(globals) = e.animator.cached_globals() {
            return Ok(e.transform * globals[index]);
        }
        Ok(e.transform * e.animator.joint_globals()[index])
    }

    /// A sphere round an animated character's body as it stands this frame
    /// (its joints, padded for flesh, clothes and hair): centre and radius.
    pub(crate) fn body_sphere(&self, id: EntityId) -> Option<crate::lamps::BodySphere> {
        /// Skin, clothes and hair beyond the joints, m.
        const PAD_M: f32 = 0.35;
        let e = self.animated.get(&id)?;
        let owned;
        let globals = match e.animator.cached_globals() {
            Some(g) => g,
            None => {
                owned = e.animator.joint_globals();
                &owned[..]
            }
        };
        let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        for g in globals {
            let p = e.transform.transform_point3(g.w_axis.truncate());
            lo = lo.min(p);
            hi = hi.max(p);
        }
        if !(lo.is_finite() && hi.is_finite()) || lo.x > hi.x {
            return None;
        }
        let centre = 0.5 * (lo + hi);
        Some((centre, (hi - centre).length() + PAD_M))
    }

    /// Let a lamp ride on an entity: `offset` is relative to it, and a
    /// spotlight's direction is taken in the entity's frame (a headlight
    /// pointing along +Z keeps pointing forward as the car turns).
    pub fn attach_lamp(
        &mut self,
        lamp: crate::lamps::LampId,
        entity: EntityId,
        offset: impl Into<Vec3>,
    ) -> EngineResult<()> {
        self.link_lamp(lamp, entity, offset.into(), None)
    }

    /// Let a lamp ride on a bone: a lantern in a hand, a torch on a helmet.
    pub fn attach_lamp_to_bone(
        &mut self,
        lamp: crate::lamps::LampId,
        entity: EntityId,
        bone: &str,
        offset: impl Into<Vec3>,
    ) -> EngineResult<()> {
        let bone = self.bone_index(entity, bone)?;
        self.link_lamp(lamp, entity, offset.into(), Some(bone))
    }

    /// The entity a lamp rides on ([`World::attach_lamp`],
    /// [`World::attach_lamp_to_bone`]), if any.
    pub fn lamp_carrier(&self, lamp: crate::lamps::LampId) -> Option<EntityId> {
        self.hierarchy.lamps.get(&lamp).map(|l| l.entity)
    }

    /// The topmost thing `id` hangs on (itself, when it hangs on nothing);
    /// none when a bone is on the way there, which moves by itself.
    pub(crate) fn carrier_of(&self, id: EntityId) -> Option<EntityId> {
        self.stands_on(id).map(|(top, _)| top)
    }

    /// As [`Self::carrier_of`], with the place of `id` on it.
    fn stands_on(&self, id: EntityId) -> Option<(EntityId, Mat4)> {
        let holder = self.entities.get(&id).and_then(|e| e.rides);
        let (mut top, mut place) = (holder.unwrap_or(id), Mat4::IDENTITY);
        while let Some(link) = self.hierarchy.links.get(&top) {
            if link.bone.is_some() {
                return None;
            }
            (top, place) = (link.parent, link.local * place);
        }
        Some((top, place))
    }

    /// What a lamp moves along with, if it hangs on anything that keeps its
    /// shape.
    pub(crate) fn lamp_carriage(
        &self,
        lamp: crate::lamps::LampId,
    ) -> Option<crate::hierarchy::Carriage> {
        let link = self.hierarchy.lamps.get(&lamp)?;
        if link.bone.is_some() {
            return None;
        }
        let (carrier, place) = self.stands_on(link.entity)?;
        let way = self.matrix_of(carrier)?;
        let rigid = |m: Mat4| {
            let m = glam::Mat3::from_mat4(m);
            (m.transpose() * m).abs_diff_eq(glam::Mat3::IDENTITY, 1e-3)
        };
        (rigid(way) && rigid(place)).then(|| crate::hierarchy::Carriage {
            carrier,
            way,
            position: place.transform_point3(link.offset),
            direction: link.direction.map(|d| place.transform_vector3(d)),
            indoors: self.rooms.lamps.contains_key(&lamp),
        })
    }

    /// The carriers of all lamps that cast shadows, each at least once.
    pub(crate) fn lamp_carriers(&self) -> impl Iterator<Item = (EntityId, Mat4)> + '_ {
        (self.hierarchy.lamps.iter())
            .filter(|(id, link)| {
                link.bone.is_none() && self.lamps.get(id).is_some_and(|(l, _)| l.shadows)
            })
            .filter_map(|(_, link)| {
                let top = self.carrier_of(link.entity)?;
                Some((top, self.matrix_of(top)?))
            })
    }

    /// Stop a lamp riding on anything; it stays where it is.
    pub fn detach_lamp(&mut self, lamp: crate::lamps::LampId) {
        if let Some(removed) = self.hierarchy.lamps.remove(&lamp) {
            if removed.bone.is_some() {
                self.hierarchy.bone_lamps = self.hierarchy.bone_lamps.saturating_sub(1);
            }
        }
    }

    pub(super) fn link_lamp(
        &mut self,
        lamp: crate::lamps::LampId,
        entity: EntityId,
        offset: Vec3,
        bone: Option<usize>,
    ) -> EngineResult<()> {
        if !offset.is_finite() {
            return Err(EngineError::InvalidValue(
                "lamp offset must be finite".into(),
            ));
        }
        let (l, _) = self.lamps.get(&lamp).ok_or(EngineError::UnknownEntity)?;
        self.matrix_of(entity).ok_or(EngineError::UnknownEntity)?;
        let direction = match l.shape {
            crate::lamps::LampShape::Spot { direction, .. } => Some(direction),
            crate::lamps::LampShape::Point => None,
        };
        if let Some(prev) = self.hierarchy.lamps.insert(
            lamp,
            crate::hierarchy::LampLink {
                entity,
                bone,
                offset,
                direction,
            },
        ) {
            if prev.bone.is_some() {
                self.hierarchy.bone_lamps = self.hierarchy.bone_lamps.saturating_sub(1);
            }
        }
        if bone.is_some() {
            self.hierarchy.bone_lamps += 1;
        }
        self.update_lamps();
        Ok(())
    }

    pub(super) fn bone_index(&self, id: EntityId, bone: &str) -> EngineResult<usize> {
        let e = self.animated.get(&id).ok_or_else(|| {
            EngineError::InvalidValue(format!("entity {id} has no skeleton (not animated)"))
        })?;
        e.animator
            .model()
            .skeleton
            .joint_index(bone)
            .ok_or_else(|| EngineError::InvalidValue(format!("no bone called {bone:?}")))
    }

    pub(super) fn link_child(
        &mut self,
        child: EntityId,
        parent: EntityId,
        local: Mat4,
        bone: Option<usize>,
    ) -> EngineResult<()> {
        if !local.is_finite() {
            return Err(EngineError::InvalidValue(
                "local place must be finite".into(),
            ));
        }
        self.matrix_of(child).ok_or(EngineError::UnknownEntity)?;
        self.matrix_of(parent).ok_or(EngineError::UnknownEntity)?;
        if self.hierarchy.is_ancestor(child, parent) {
            return Err(EngineError::InvalidValue(format!(
                "can't attach {child} below itself"
            )));
        }
        if self
            .physics
            .body_kind(child)
            .is_some_and(|k| k == crate::physics::BodyKind::Dynamic)
        {
            return Err(EngineError::InvalidValue(format!(
                "{child} has a dynamic body; physics moves it, so it can't follow a parent"
            )));
        }
        self.hierarchy.link(
            child,
            crate::hierarchy::Link {
                parent,
                local,
                bone,
            },
        );
        self.update_subtree(child)?;
        self.ground_status_may_change(child);
        Ok(())
    }

    /// Whether `id` hangs (through any number of parents) on an animated
    /// entity: a sword in a hand, a lantern on a belt. Such things move
    /// with every frame of the animation, and feet never stand on them.
    pub(crate) fn rides_on_animated(&self, id: EntityId) -> bool {
        let mut at = id;
        // A chain longer than this is no character's gear.
        for _ in 0..16 {
            match self.hierarchy.links.get(&at) {
                Some(link) if self.animated.contains_key(&link.parent) => return true,
                Some(link) => at = link.parent,
                None => return false,
            }
        }
        false
    }

    /// `id` and everything below it were linked or let go: whether each
    /// counts as ground may have changed.
    fn ground_status_may_change(&mut self, id: EntityId) {
        let mut stack = vec![id];
        while let Some(e) = stack.pop() {
            self.ground.mark_dirty(e);
            stack.extend_from_slice(self.hierarchy.children_of(e));
        }
    }

    pub(super) fn matrix_of(&self, id: EntityId) -> Option<Mat4> {
        if let Some(e) = self.entities.get(&id) {
            return Some(e.transform);
        }
        if let Some(e) = self.animated.get(&id) {
            return Some(e.transform);
        }
        self.hierarchy.pivots.get(&id).copied()
    }

    /// The space an entity is in (a pivot's is the default one).
    pub(super) fn space_of(&self, id: EntityId) -> SpaceId {
        let mesh = self.entities.get(&id).map(|e| e.space());
        mesh.or_else(|| self.animated.get(&id).map(|e| e.space()))
            .unwrap_or(SpaceId::DEFAULT)
    }

    pub(super) fn write_matrix(&mut self, id: EntityId, m: Mat4) -> EngineResult<()> {
        if let Some(e) = self.entities.get_mut(&id) {
            if !crate::hierarchy::same_up_to_rounding(e.transform, m) {
                e.transform = m;
                e.bump_xform();
                self.touch(id);
            }
            return Ok(());
        }
        if let Some(e) = self.animated.get_mut(&id) {
            e.transform = m;
            return Ok(());
        }
        if let Some(p) = self.hierarchy.pivots.get_mut(&id) {
            *p = m;
            return Ok(());
        }
        Err(EngineError::UnknownEntity)
    }

    /// Recompute where everything below `id` is (and `id` itself when it is
    /// a child).
    pub(super) fn update_subtree(&mut self, id: EntityId) -> EngineResult<()> {
        let mut poses: HashMap<EntityId, Vec<Mat4>> = HashMap::default();
        for e in self.hierarchy.subtree(id) {
            self.place_child(e, &mut poses)?;
        }
        self.update_lamps();
        Ok(())
    }

    pub(super) fn place_child(
        &mut self,
        id: EntityId,
        poses: &mut HashMap<EntityId, Vec<Mat4>>,
    ) -> EngineResult<()> {
        let Some(link) = self.hierarchy.links.get(&id).copied() else {
            return Ok(());
        };
        let frame = self.link_frame(link.parent, link.bone, poses)?;
        self.write_matrix(id, frame * link.local)
    }

    /// World matrix of a parent, or of one of its bones.
    pub(super) fn link_frame(
        &self,
        parent: EntityId,
        bone: Option<usize>,
        poses: &mut HashMap<EntityId, Vec<Mat4>>,
    ) -> EngineResult<Mat4> {
        let frame = self.matrix_of(parent).ok_or(EngineError::UnknownEntity)?;
        let Some(bone) = bone else {
            return Ok(frame);
        };
        if let Some(globals) = self
            .animated
            .get(&parent)
            .and_then(|e| e.animator.cached_globals())
        {
            return Ok(frame * globals.get(bone).copied().unwrap_or(Mat4::IDENTITY));
        }
        let pose = match poses.get(&parent) {
            Some(p) => p,
            None => {
                let e = self
                    .animated
                    .get(&parent)
                    .ok_or(EngineError::UnknownEntity)?;
                poses.entry(parent).or_insert(e.animator.joint_globals())
            }
        };
        Ok(frame * pose.get(bone).copied().unwrap_or(Mat4::IDENTITY))
    }

    pub(super) fn update_lamps(&mut self) {
        if self.hierarchy.lamps.is_empty() {
            return;
        }
        let mut poses = HashMap::default();
        let links: Vec<_> = self.hierarchy.lamps.iter().map(|(k, v)| (*k, *v)).collect();
        for (id, link) in links {
            let Ok(frame) = self.link_frame(link.entity, link.bone, &mut poses) else {
                continue;
            };
            if let Some((lamp, _)) = self.lamps.get_mut(&id) {
                crate::hierarchy::place_lamp(lamp, &link, frame);
            }
        }
    }

    /// Once a frame after animation and physics: children follow parents
    /// that moved by themselves (bodies, bones) and lamps follow their
    /// entities. Static hierarchy roots are skipped in O(1).
    pub(crate) fn tick_hierarchy(&mut self) {
        if self.hierarchy.links.is_empty() && self.hierarchy.lamps.is_empty() {
            return;
        }
        self.hierarchy.ensure_roots();
        let dirty_roots = std::mem::take(&mut self.hierarchy.dirty_roots);
        let mut any_updated = false;
        if !self.hierarchy.cached_roots.is_empty() {
            let cached = std::mem::take(&mut self.hierarchy.cached_roots);
            let mut poses = HashMap::default();
            for entry in &cached {
                if !entry.has_bone_link && !dirty_roots.contains(&entry.root) {
                    continue;
                }
                any_updated = true;
                for &id in &entry.subtree {
                    let _ = self.place_child(id, &mut poses);
                }
            }
            self.hierarchy.cached_roots = cached;
        }
        let need_lamps = !self.hierarchy.lamps.is_empty()
            && (any_updated || self.hierarchy.lamps_dirty || self.hierarchy.bone_lamps > 0);
        self.hierarchy.lamps_dirty = false;
        if need_lamps {
            self.update_lamps();
        }
    }
}
