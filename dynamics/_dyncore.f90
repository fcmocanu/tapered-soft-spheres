! pss.dynamics Fortran kernels (compiled with f2py into the Python extension _dyncore).
!
! Derived from the dynamics-analysis kit written by Camille Scalliet (createtimes.f90,
! computefs.f90, msd.f90; originals kept unmodified in dynamics/legacy/). The time
! protocol (ntw origins separated by deltatw, ntau log-spaced lags up to taumax, all in MD
! steps) and the Fs estimator (average of cos(q.dr) over a shell of lattice q vectors and
! over time origins, with first-half/second-half origin averages as an aging test) are
! kept. Changes with respect to the original:
!   * q vectors are passed in. Python offers the original set (integer vectors n with
!     |n| in [q0-dq, q0+dq], used directly as q; for q0 = 7.2, dq = 0.05 only |n|^2 = 52,
!     i.e. |q| = 7.211 and 16 vectors) or a shell of reciprocal-lattice vectors 2 pi n / L
!     in a proper half space (any q0, many more directions);
!   * box lengths are passed in (the original parsed the box as 2*xhi, used only for a
!     loop bound);
!   * the centre-of-mass correction is applied (the original wrote outside the array);
!   * particle selection is a per-origin weight array (type, diameter range, ... chosen in
!     Python), not an exact comparison of a real column with 1;
!   * frames are addressed by explicit index tables built from the timesteps in the file,
!     so a missing or extra frame is detected instead of silently shifting the analysis;
!   * the isotropic estimator <sin(q0 r)/(q0 r)>, the non-Gaussian parameter and the
!     number of (origin) samples per lag are returned as well;
!   * the time grid can be generated either exactly as the original (legacy = 1: base
!     taumax**(1./ntau) evaluated in single precision, needed to read dumps written with
!     the original 'times') or fully in double precision (legacy = 0).
! All array indices passed from Python are 0-based.

module dyncore
  implicit none
  integer, parameter :: dp = selected_real_kind(12)
  real(dp), parameter :: pi = 3.14159265358979323846_dp
contains

  ! ---------------------------------------------------------------- time grid
  subroutine times_count(ntw, deltatw, ntau, taumax, legacy, ntau_eff, nsave)
    integer, intent(in)  :: ntw, deltatw, ntau, taumax, legacy
    integer, intent(out) :: ntau_eff, nsave
    integer :: tau(max(ntau,1)), tw(max(ntw,1))
    integer, allocatable :: s(:)
    call lags(ntau, taumax, legacy, tau, ntau_eff)
    call origins(ntw, deltatw, tw)
    call savelist(ntw, tw, ntau_eff, tau(1:ntau_eff), s)
    nsave = size(s)
  end subroutine times_count

  subroutine times_fill(ntw, deltatw, ntau, taumax, legacy, ntau_eff, nsave, tw, tau, tosave)
    integer, intent(in)  :: ntw, deltatw, ntau, taumax, legacy, ntau_eff, nsave
    integer, intent(out) :: tw(ntw), tau(ntau_eff), tosave(nsave)
    integer :: tmp(max(ntau,1)), k
    integer, allocatable :: s(:)
    call lags(ntau, taumax, legacy, tmp, k)
    if (k /= ntau_eff) stop 'times_fill: inconsistent ntau_eff'
    tau = tmp(1:k)
    call origins(ntw, deltatw, tw)
    call savelist(ntw, tw, k, tau, s)
    if (size(s) /= nsave) stop 'times_fill: inconsistent nsave'
    tosave = s
  end subroutine times_fill

  subroutine lags(ntau, taumax, legacy, tau, k)
    integer, intent(in)  :: ntau, taumax, legacy
    integer, intent(out) :: tau(:), k
    integer :: i, v
    real(dp) :: t4, t8
    k = 0
    ! as in the original: single-precision base stored in a real(dp) variable, then t**i in
    ! double precision
    t4 = (taumax)**(1./(ntau))
    t8 = real(taumax, dp)**(1.0_dp/ntau)
    do i = 1, ntau
       if (legacy == 1) then
          v = int(t4**i)
       else
          v = int(t8**i + 1.0e-9_dp)
       end if
       if (v < 1) cycle
       if (k == 0) then
          k = 1; tau(1) = v
       else if (v /= tau(k)) then
          k = k + 1; tau(k) = v
       end if
    end do
  end subroutine lags

  subroutine origins(ntw, deltatw, tw)
    integer, intent(in)  :: ntw, deltatw
    integer, intent(out) :: tw(:)
    integer :: i
    do i = 1, ntw
       tw(i) = (i - 1) * deltatw
    end do
  end subroutine origins

  ! sorted, unique list of all tw and tw + tau with tw + tau <= tw(last) + tau(last); includes 0
  subroutine savelist(ntw, tw, ntau, tau, s)
    integer, intent(in) :: ntw, ntau, tw(ntw), tau(ntau)
    integer, allocatable, intent(out) :: s(:)
    integer, allocatable :: a(:)
    integer :: i, j, n, nsteps, m
    nsteps = tw(ntw) + tau(ntau)
    allocate(a(ntw * (ntau + 1)))
    n = 0
    do i = 1, ntw
       n = n + 1; a(n) = tw(i)
       do j = 1, ntau
          if (tw(i) + tau(j) <= nsteps) then
             n = n + 1; a(n) = tw(i) + tau(j)
          end if
       end do
    end do
    call isort(a(1:n))
    m = 1
    do i = 2, n
       if (a(i) /= a(m)) then
          m = m + 1; a(m) = a(i)
       end if
    end do
    allocate(s(m)); s = a(1:m)
  end subroutine savelist

  subroutine isort(a)                      ! heap sort (the original used O(n^2))
    integer, intent(inout) :: a(:)
    integer :: n, i, t
    n = size(a)
    do i = n/2, 1, -1
       call sift(a, i, n)
    end do
    do i = n, 2, -1
       t = a(1); a(1) = a(i); a(i) = t
       call sift(a, 1, i - 1)
    end do
  end subroutine isort

  subroutine sift(a, start, n)
    integer, intent(inout) :: a(:)
    integer, intent(in) :: start, n
    integer :: root, child, t
    root = start
    do while (2*root <= n)
       child = 2*root
       if (child < n) then
          if (a(child) < a(child+1)) child = child + 1
       end if
       if (a(root) < a(child)) then
          t = a(root); a(root) = a(child); a(child) = t; root = child
       else
          return
       end if
    end do
  end subroutine sift

  ! ---------------------------------------------------------------- q vectors
  subroutine qvec_count(box, q0, dq, nq)
    real(dp), intent(in) :: box(3), q0, dq
    integer, intent(out) :: nq
    real(dp) :: dummy(3,1)
    call qvec_scan(box, q0, dq, 0, dummy, nq)
  end subroutine qvec_count

  subroutine qvec_fill(box, q0, dq, nq, qv)
    real(dp), intent(in) :: box(3), q0, dq
    integer, intent(in) :: nq
    real(dp), intent(out) :: qv(3, nq)
    integer :: n
    call qvec_scan(box, q0, dq, nq, qv, n)
    if (n /= nq) stop 'qvec_fill: inconsistent count'
  end subroutine qvec_fill

  subroutine qvec_scan(box, q0, dq, cap, qv, n)
    real(dp), intent(in) :: box(3), q0, dq
    integer, intent(in) :: cap
    real(dp), intent(inout) :: qv(:,:)
    integer, intent(out) :: n
    integer :: nx, ny, nz, mx(3)
    real(dp) :: k(3), f(3), km
    f = 2.0_dp * pi / box
    mx = ceiling((q0 + dq) / f)
    n = 0
    do nz = 0, mx(3)
       do ny = -mx(2), mx(2)
          do nx = -mx(1), mx(1)
             ! half space: kz > 0, or kz = 0 and ky > 0, or kz = ky = 0 and kx > 0
             if (nz == 0 .and. (ny < 0 .or. (ny == 0 .and. nx <= 0))) cycle
             k = f * [real(nx, dp), real(ny, dp), real(nz, dp)]
             km = sqrt(sum(k*k))
             if (km >= q0 - dq .and. km <= q0 + dq) then
                n = n + 1
                if (cap > 0) qv(:, n) = k
             end if
          end do
       end do
    end do
  end subroutine qvec_scan

  ! ---------------------------------------------------------------- preprocessing
  subroutine remove_com(nf, n, pos)
    integer, intent(in) :: nf, n
    real(dp), intent(inout) :: pos(3, n, nf)
    integer :: j, d
    do j = 1, nf
       do d = 1, 3
          pos(d, :, j) = pos(d, :, j) - sum(pos(d, :, j)) / n
       end do
    end do
  end subroutine remove_com

  ! ---------------------------------------------------------------- Fs(q,t)
  ! pos(3,n,nf): unwrapped positions; iorig(no): frame index of each origin;
  ! ilag(no,nl): frame index of origin + lag, or -1 if that frame does not exist;
  ! w(n,no): particle weights per origin (0/1 selection); qv(3,nq): q vectors; qiso: |q|
  ! for the isotropic estimator. Outputs per lag: fs (average over q vectors and origins),
  ! fs2 (average of the per-(q, origin) fs squared), fsbeg / fsend (first / second half of
  ! the origins), fsiso (<sin(q r)/(q r)>), nsamp (number of origins used).
  subroutine fs_self(nf, n, no, nl, nq, pos, iorig, ilag, w, qv, qiso, &
                     fs, fs2, fsbeg, fsend, fsiso, nsamp)
    integer, intent(in) :: nf, n, no, nl, nq
    real(dp), intent(in) :: pos(3, n, nf), w(n, no), qv(3, nq), qiso
    integer, intent(in) :: iorig(no), ilag(no, nl)
    real(dp), intent(out) :: fs(nl), fs2(nl), fsbeg(nl), fsend(nl), fsiso(nl)
    integer, intent(out) :: nsamp(nl)
    integer :: o, l, k, i, j0, j1, nb, ne, mid, ns
    real(dp) :: dr(3), c, wsum, r, x, acc, accb, acce, acc2, acci
    mid = no / 2
    do l = 1, nl
       acc = 0; acc2 = 0; accb = 0; acce = 0; acci = 0
       ns = 0; nb = 0; ne = 0
       !$omp parallel do private(o,k,i,j0,j1,dr,c,wsum,r,x) reduction(+:acc,acc2,accb,acce,acci,nb,ne,ns)
       do o = 1, no
          j0 = iorig(o) + 1
          if (ilag(o, l) < 0) cycle
          j1 = ilag(o, l) + 1
          wsum = sum(w(:, o))
          if (wsum <= 0) cycle
          ns = ns + 1
          x = 0
          do i = 1, n
             if (w(i, o) == 0) cycle
             dr = pos(:, i, j1) - pos(:, i, j0)
             r = sqrt(sum(dr*dr)) * qiso
             if (r > 1.0e-12_dp) then
                x = x + w(i, o) * sin(r) / r
             else
                x = x + w(i, o)
             end if
          end do
          acci = acci + x / wsum
          do k = 1, nq
             c = 0
             do i = 1, n
                if (w(i, o) == 0) cycle
                dr = pos(:, i, j1) - pos(:, i, j0)
                c = c + w(i, o) * cos(sum(qv(:, k) * dr))
             end do
             c = c / wsum
             acc = acc + c; acc2 = acc2 + c*c
             if (o <= mid) then
                accb = accb + c
             else
                acce = acce + c
             end if
          end do
          if (o <= mid) then
             nb = nb + 1
          else
             ne = ne + 1
          end if
       end do
       !$omp end parallel do
       nsamp(l) = ns
       if (nsamp(l) > 0) then
          fs(l) = acc / (nsamp(l) * nq); fs2(l) = acc2 / (nsamp(l) * nq); fsiso(l) = acci / nsamp(l)
       else
          fs(l) = -2; fs2(l) = -2; fsiso(l) = -2
       end if
       fsbeg(l) = -2; fsend(l) = -2
       if (nb > 0) fsbeg(l) = accb / (nb * nq)
       if (ne > 0) fsend(l) = acce / (ne * nq)
    end do
  end subroutine fs_self

  ! ---------------------------------------------------------------- MSD
  ! msd: weighted mean |dr|^2 averaged over origins; msdbeg/msdend: origin halves;
  ! alpha2: non-Gaussian parameter 3<r^4>/(5<r^2>^2) - 1.
  subroutine msd_self(nf, n, no, nl, pos, iorig, ilag, w, msd, msdbeg, msdend, alpha2, nsamp)
    integer, intent(in) :: nf, n, no, nl
    real(dp), intent(in) :: pos(3, n, nf), w(n, no)
    integer, intent(in) :: iorig(no), ilag(no, nl)
    real(dp), intent(out) :: msd(nl), msdbeg(nl), msdend(nl), alpha2(nl)
    integer, intent(out) :: nsamp(nl)
    integer :: o, l, i, j0, j1, nb, ne, mid, ns
    real(dp) :: dr(3), r2, s2, s4, wsum, a2, a4, ab, ae
    mid = no / 2
    do l = 1, nl
       a2 = 0; a4 = 0; ab = 0; ae = 0; nb = 0; ne = 0; ns = 0
       !$omp parallel do private(o,i,j0,j1,dr,r2,s2,s4,wsum) reduction(+:a2,a4,ab,ae,nb,ne,ns)
       do o = 1, no
          if (ilag(o, l) < 0) cycle
          j0 = iorig(o) + 1; j1 = ilag(o, l) + 1
          wsum = sum(w(:, o))
          if (wsum <= 0) cycle
          ns = ns + 1
          s2 = 0; s4 = 0
          do i = 1, n
             if (w(i, o) == 0) cycle
             dr = pos(:, i, j1) - pos(:, i, j0)
             r2 = sum(dr*dr)
             s2 = s2 + w(i, o) * r2; s4 = s4 + w(i, o) * r2 * r2
          end do
          s2 = s2 / wsum; s4 = s4 / wsum
          a2 = a2 + s2; a4 = a4 + s4
          if (o <= mid) then
             ab = ab + s2; nb = nb + 1
          else
             ae = ae + s2; ne = ne + 1
          end if
       end do
       !$omp end parallel do
       nsamp(l) = ns
       msd(l) = -1; alpha2(l) = 0; msdbeg(l) = -1; msdend(l) = -1
       if (nsamp(l) > 0) then
          msd(l) = a2 / nsamp(l)
          if (msd(l) > 0) alpha2(l) = 3.0_dp * (a4 / nsamp(l)) / (5.0_dp * msd(l)**2) - 1.0_dp
       end if
       if (nb > 0) msdbeg(l) = ab / nb
       if (ne > 0) msdend(l) = ae / ne
    end do
  end subroutine msd_self

end module dyncore
